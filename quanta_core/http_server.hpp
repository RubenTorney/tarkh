// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once

#include "bpe.hpp"
#include "inkling2.hpp"
#include "minicpm5.hpp"
#include "minicpm5_dspark.hpp"
#include "nanbeige.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_eagle3.hpp"
#include "qwen4_mtp.hpp"
#include "qwen4_vision.hpp"
#include "qwen4exp.hpp"
#include "kv_disk_cache.hpp"
#include "prompt_lookup.hpp"
#include "speculate.hpp"
#include "tarkh_telemetry.hpp"
#include <type_traits>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <cctype>
#include <poll.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

namespace qc {

// ============================================================================
// Minimal Zero-Dependency JSON Parser & Escaper
// ============================================================================

struct Json {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    const Json * get(const std::string & k) const {
        if (type != Object) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    std::string as_str(const std::string & def = "") const { return type == String ? str : def; }
    double as_num(double def = 0.0) const { return type == Number ? num : def; }
    bool as_bool(bool def = false) const { return type == Bool ? b : def; }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view s) : s_(s) {}
    bool parse(Json & out) {
        skip_ws();
        return parse_val(out);
    }
private:
    std::string_view s_;
    size_t i_ = 0;

    void skip_ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\r' || s_[i_] == '\n')) ++i_;
    }
    bool parse_val(Json & out) {
        skip_ws();
        if (i_ >= s_.size()) return false;
        char c = s_[i_];
        if (c == '{') return parse_obj(out);
        if (c == '[') return parse_arr(out);
        if (c == '"') { out.type = Json::String; return parse_str(out.str); }
        if (c == 't' && s_.compare(i_, 4, "true") == 0) { i_ += 4; out.type = Json::Bool; out.b = true; return true; }
        if (c == 'f' && s_.compare(i_, 5, "false") == 0) { i_ += 5; out.type = Json::Bool; out.b = false; return true; }
        if (c == 'n' && s_.compare(i_, 4, "null") == 0) { i_ += 4; out.type = Json::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t end_i = i_;
            while (end_i < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[end_i])) ||
                   s_[end_i] == '-' || s_[end_i] == '+' || s_[end_i] == '.' || s_[end_i] == 'e' || s_[end_i] == 'E')) {
                ++end_i;
            }
            std::string tmp(s_.substr(i_, end_i - i_));
            char * end = nullptr;
            out.num = std::strtod(tmp.c_str(), &end);
            if (end == tmp.c_str()) return false;
            i_ += static_cast<size_t>(end - tmp.c_str());
            out.type = Json::Number;
            return true;
        }
        return false;
    }
    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp < 0x80) out.push_back(static_cast<char>(cp));
        else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    bool parse_hex4(uint32_t & v) {
        if (i_ + 4 > s_.size()) return false;
        v = 0;
        for (int k = 0; k < 4; ++k) {
            char h = s_[i_++];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') v |= static_cast<uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') v |= static_cast<uint32_t>(h - 'A' + 10);
            else return false;
        }
        return true;
    }
    bool parse_str(std::string & out) {
        if (i_ >= s_.size() || s_[i_] != '"') return false;
        ++i_;
        out.clear();
        while (i_ < s_.size()) {
            char c = s_[i_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i_ >= s_.size()) return false;
                char e = s_[i_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && i_ + 6 <= s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                            i_ += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_arr(Json & out) {
        out.type = Json::Array;
        out.arr.clear();
        ++i_;
        skip_ws();
        if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
        while (i_ < s_.size()) {
            Json elem;
            if (!parse_val(elem)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
            if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
            return false;
        }
        return false;
    }
    bool parse_obj(Json & out) {
        out.type = Json::Object;
        out.obj.clear();
        ++i_;
        skip_ws();
        if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
        while (i_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_str(key)) return false;
            skip_ws();
            if (i_ >= s_.size() || s_[i_] != ':') return false;
            ++i_;
            Json val;
            if (!parse_val(val)) return false;
            out.obj[std::move(key)] = std::move(val);
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
            if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
            return false;
        }
        return false;
    }
};

inline std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

inline std::string json_stringify(const Json & v) {
    switch (v.type) {
        case Json::Null: return "null";
        case Json::Bool: return v.b ? "true" : "false";
        case Json::Number: {
            char buf[64];
            if (std::isfinite(v.num) && std::floor(v.num) == v.num && std::abs(v.num) < 9e15) {
                std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v.num));
            } else {
                std::snprintf(buf, sizeof(buf), "%.10g", v.num);
            }
            return buf;
        }
        case Json::String: return "\"" + json_escape(v.str) + "\"";
        case Json::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out.push_back(',');
                out += json_stringify(v.arr[i]);
            }
            out.push_back(']');
            return out;
        }
        case Json::Object: {
            std::string out = "{";
            bool first = true;
            for (const auto & kv : v.obj) {
                if (!first) out.push_back(',');
                first = false;
                out += "\"" + json_escape(kv.first) + "\":" + json_stringify(kv.second);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

struct ParsedToolCall {
    std::string name;
    std::string arguments_json;
};

// Helper: unwrap optional <![CDATA[...]]> wrapper around XML parameter values
inline std::string unwrap_cdata(std::string s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == '\n' || s[a] == '\r')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    s = s.substr(a, b - a);
    const std::string cd_open = "<![CDATA[";
    const std::string cd_close = "]]>";
    if (s.size() >= cd_open.size() + cd_close.size() &&
        s.compare(0, cd_open.size(), cd_open) == 0 &&
        s.compare(s.size() - cd_close.size(), cd_close.size(), cd_close) == 0) {
        return s.substr(cd_open.size(), s.size() - cd_open.size() - cd_close.size());
    }
    return s;
}

// Parses Hermes/Qwen/MiniCPM tool calls into OpenAI-compatible function calls:
//   1) <tool_call>{"name":..., "arguments":...}</tool_call> (Hermes / Qwen JSON)
//   2) <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call> (Qwen4 XML)
//   3) <function name="NAME"><param name="K">V</param></function> (MiniCPM5 XML + CDATA)
//   4) Bare JSON fallback {"name":"...", "arguments":{...}} restricted to allowed_names
inline std::vector<ParsedToolCall> parse_tool_calls(
    const std::string & content,
    std::string & clean_text,
    const std::vector<std::string> & allowed_names = {}) {
    std::vector<ParsedToolCall> calls;
    clean_text.clear();

    auto is_allowed = [&](const std::string & nm) -> bool {
        if (nm.empty()) return false;
        if (allowed_names.empty()) return true;
        return std::find(allowed_names.begin(), allowed_names.end(), nm) != allowed_names.end();
    };

    auto parse_xml_params = [&](const std::string & body, const std::string & p_open, const std::string & p_close, bool attr_name) -> std::string {
        std::string args = "{";
        bool first_arg = true;
        size_t p_cur = 0;
        while (true) {
            size_t ps = body.find(p_open, p_cur);
            if (ps == std::string::npos) break;
            size_t pgt = body.find('>', ps + p_open.size());
            if (pgt == std::string::npos) break;
            std::string raw_key = body.substr(ps + p_open.size(), pgt - (ps + p_open.size()));
            std::string pkey = raw_key;
            if (attr_name) {
                size_t q1 = raw_key.find('"');
                size_t q2 = (q1 != std::string::npos) ? raw_key.find('"', q1 + 1) : std::string::npos;
                if (q1 != std::string::npos && q2 != std::string::npos) pkey = raw_key.substr(q1 + 1, q2 - q1 - 1);
            }
            size_t pe = body.find(p_close, pgt + 1);
            std::string pval = unwrap_cdata(
                (pe == std::string::npos) ? body.substr(pgt + 1) : body.substr(pgt + 1, pe - (pgt + 1)));
            if (!first_arg) args.push_back(',');
            first_arg = false;
            Json parsed_val;
            bool raw_json = false;
            if (!pval.empty() && (pval[0] == '{' || pval[0] == '[' || pval == "true" || pval == "false" || pval == "null")) {
                JsonParser vp(pval);
                if (vp.parse(parsed_val)) raw_json = true;
            }
            args += "\"" + json_escape(pkey) + "\":";
            args += raw_json ? json_stringify(parsed_val) : ("\"" + json_escape(pval) + "\"");
            if (pe == std::string::npos) break;
            p_cur = pe + p_close.size();
        }
        args.push_back('}');
        return args;
    };

    auto parse_inner_block = [&](const std::string & inner) -> bool {
        size_t a = 0;
        while (a < inner.size() && std::isspace(static_cast<unsigned char>(inner[a]))) ++a;
        size_t b = inner.size();
        while (b > a && std::isspace(static_cast<unsigned char>(inner[b - 1]))) --b;
        std::string trimmed = inner.substr(a, b - a);
        if (trimmed.empty()) return false;

        // A) Standard JSON: {"name": "...", "arguments": {...}}
        if (trimmed[0] == '{') {
            Json obj;
            JsonParser jp(trimmed);
            if (jp.parse(obj) && obj.type == Json::Object) {
                const auto * nm = obj.get("name");
                if (nm && nm->type == Json::String && is_allowed(nm->str)) {
                    std::string args = "{}";
                    if (const auto * ag = obj.get("arguments")) {
                        if (ag->type == Json::String) args = ag->str;
                        else args = json_stringify(*ag);
                    }
                    calls.push_back({nm->str, std::move(args)});
                    return true;
                }
            }
        }
        // B) Qwen4 XML: <function=NAME><parameter=K>V</parameter></function>
        const std::string fn_eq = "<function=";
        size_t fe = trimmed.find(fn_eq);
        if (fe != std::string::npos) {
            size_t gt = trimmed.find('>', fe + fn_eq.size());
            if (gt != std::string::npos) {
                std::string fn_name = trimmed.substr(fe + fn_eq.size(), gt - (fe + fn_eq.size()));
                if (is_allowed(fn_name)) {
                    calls.push_back({fn_name, parse_xml_params(trimmed.substr(gt + 1), "<parameter=", "</parameter>", false)});
                    return true;
                }
            }
        }
        // C) MiniCPM5 XML: <function name="NAME"><param name="K">V</param></function>
        const std::string fn_attr = "<function name=\"";
        size_t fa = trimmed.find(fn_attr);
        if (fa != std::string::npos) {
            size_t q2 = trimmed.find('"', fa + fn_attr.size());
            size_t gt = (q2 != std::string::npos) ? trimmed.find('>', q2 + 1) : std::string::npos;
            if (q2 != std::string::npos && gt != std::string::npos) {
                std::string fn_name = trimmed.substr(fa + fn_attr.size(), q2 - (fa + fn_attr.size()));
                if (is_allowed(fn_name)) {
                    const bool has_param = (trimmed.find("<param ", gt + 1) != std::string::npos);
                    std::string args = has_param
                        ? parse_xml_params(trimmed.substr(gt + 1), "<param ", "</param>", true)
                        : parse_xml_params(trimmed.substr(gt + 1), "<parameter ", "</parameter>", true);
                    calls.push_back({fn_name, std::move(args)});
                    return true;
                }
            }
        }
        return false;
    };

    // Pass 1: <tool_call>...</tool_call> blocks
    const std::string open_tag = "<tool_call>";
    const std::string close_tag = "</tool_call>";
    size_t pos = 0;
    while (pos < content.size()) {
        size_t s = content.find(open_tag, pos);
        if (s == std::string::npos) {
            clean_text.append(content, pos, std::string::npos);
            break;
        }
        clean_text.append(content, pos, s - pos);
        size_t body_start = s + open_tag.size();
        size_t e = content.find(close_tag, body_start);
        std::string inner = (e == std::string::npos)
            ? content.substr(body_start)
            : content.substr(body_start, e - body_start);
        pos = (e == std::string::npos) ? content.size() : (e + close_tag.size());
        parse_inner_block(inner);
    }

    // Pass 2: Bare <function name="...">...</function> or <function=...>...</function> (MiniCPM5 / Qwen4 without <tool_call>)
    if (calls.empty()) {
        std::string rem = clean_text;
        clean_text.clear();
        pos = 0;
        while (pos < rem.size()) {
            size_t s1 = rem.find("<function name=\"", pos);
            size_t s2 = rem.find("<function=", pos);
            size_t s = std::min(s1, s2);
            if (s == std::string::npos) {
                clean_text.append(rem, pos, std::string::npos);
                break;
            }
            clean_text.append(rem, pos, s - pos);
            size_t e = rem.find("</function>", s);
            std::string blk = (e == std::string::npos)
                ? rem.substr(s)
                : rem.substr(s, e + 11 - s);
            pos = (e == std::string::npos) ? rem.size() : (e + 11);
            if (!parse_inner_block(blk)) {
                clean_text.append(blk);
            }
        }
    }

    // Pass 3: Bare JSON fallback {"name": "<allowed_tool>", "arguments": {...}} (when model omits XML tags)
    if (calls.empty()) {
        size_t scan = 0;
        while (scan < content.size()) {
            size_t brace = content.find('{', scan);
            if (brace == std::string::npos) break;
            Json obj;
            JsonParser jp(std::string_view(content).substr(brace));
            if (jp.parse(obj) && obj.type == Json::Object) {
                const auto * nm = obj.get("name");
                const auto * ag = obj.get("arguments");
                if (nm && nm->type == Json::String && ag && is_allowed(nm->str)) {
                    std::string args = (ag->type == Json::String) ? ag->str : json_stringify(*ag);
                    calls.push_back({nm->str, std::move(args)});
                    clean_text = content.substr(0, brace);
                    break;
                }
            }
            scan = brace + 1;
        }
    }

    if (!calls.empty()) {
        size_t a = 0;
        while (a < clean_text.size() && std::isspace(static_cast<unsigned char>(clean_text[a]))) ++a;
        size_t b = clean_text.size();
        while (b > a && std::isspace(static_cast<unsigned char>(clean_text[b - 1]))) --b;
        clean_text = clean_text.substr(a, b - a);
    }
    return calls;
}

// ============================================================================
// OpenAI / llama.cpp-Compatible Sampling Parameters & Zero-Overhead Sampler
// ============================================================================

struct SamplingParams {
    float temperature = 0.7f;
    float top_p = 0.95f;
    int top_k = 64;
    float min_p = 0.05f;
    float repeat_penalty = 1.0f;
    bool repeat_penalty_explicit = false;
    int repeat_last_n = 64;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    bool has_seed = false;
    uint64_t seed = 0;

    bool has_penalties(bool /*greedy*/ = false) const {
        return std::abs(repeat_penalty - 1.0f) > 1e-5f ||
               std::abs(frequency_penalty) > 1e-5f ||
               std::abs(presence_penalty) > 1e-5f;
    }
};

inline SamplingParams parse_sampling_params_json(const Json & req, float default_temp) {
    SamplingParams sp;
    sp.temperature       = static_cast<float>(req.get("temperature") ? req.get("temperature")->as_num(default_temp) : default_temp);
    sp.top_p             = static_cast<float>(req.get("top_p") ? req.get("top_p")->as_num(0.95) : 0.95);
    sp.top_k             = static_cast<int>(req.get("top_k") ? req.get("top_k")->as_num(64) : 64);
    sp.min_p             = static_cast<float>(req.get("min_p") ? req.get("min_p")->as_num(0.05) : 0.05);
    if (const auto * rp = req.get("repeat_penalty"); rp && rp->type == Json::Number) {
        sp.repeat_penalty = static_cast<float>(rp->num);
        sp.repeat_penalty_explicit = true;
    } else {
        sp.repeat_penalty = (sp.temperature <= 1e-5f) ? 1.0f : 1.05f;
        sp.repeat_penalty_explicit = false;
    }
    sp.repeat_last_n     = static_cast<int>(req.get("repeat_last_n") ? req.get("repeat_last_n")->as_num(64) : 64);
    sp.frequency_penalty = static_cast<float>(req.get("frequency_penalty") ? req.get("frequency_penalty")->as_num(0.0) : 0.0);
    sp.presence_penalty  = static_cast<float>(req.get("presence_penalty") ? req.get("presence_penalty")->as_num(0.0) : 0.0);
    if (const auto * sd = req.get("seed"); sd && sd->type == Json::Number) {
        sp.has_seed = true;
        sp.seed = static_cast<uint64_t>(static_cast<int64_t>(sd->num));
    }
    return sp;
}

inline int32_t sample_logits(const float * logits, int V,
                             const SamplingParams & sp,
                             const std::map<int32_t, float> & bias,
                             const int32_t * recent, int n_recent, int gen_start_idx,
                             std::mt19937_64 & rng) {
    if (V <= 0 || !logits) return 0;

    // Build compact sorted override list for ONLY touched token IDs (bias + recent window).
    // Avoids O(V log N) map lookups or O(V) 1 MiB logit copies on 248K vocabularies!
    std::vector<std::pair<int32_t, float>> overrides;
    const bool is_greedy = (sp.temperature <= 1e-5f);
    const bool apply_rep = std::abs(sp.repeat_penalty - 1.0f) > 1e-5f &&
                           sp.repeat_last_n != 0;
    const bool use_pen = sp.has_penalties(is_greedy) && recent != nullptr && n_recent > 0;
    if (!bias.empty() || use_pen) {
        struct TokStat {
            float bias_v = 0.0f;
            bool in_rep = false;
            int gen_cnt = 0;
        };
        std::map<int32_t, TokStat> stats;
        for (const auto & [id, b] : bias) {
            if (id >= 0 && id < V) stats[id].bias_v = b;
        }
        if (use_pen) {
            if (apply_rep) {
                const int r0 = (sp.repeat_last_n < 0) ? 0 : std::max(0, n_recent - sp.repeat_last_n);
                for (int i = r0; i < n_recent; ++i) {
                    const int32_t id = recent[i];
                    if (id >= 0 && id < V) stats[id].in_rep = true;
                }
            }
            if (std::abs(sp.frequency_penalty) > 1e-5f || std::abs(sp.presence_penalty) > 1e-5f) {
                const int g0 = std::max(0, std::min(gen_start_idx, n_recent));
                for (int i = g0; i < n_recent; ++i) {
                    const int32_t id = recent[i];
                    if (id >= 0 && id < V) stats[id].gen_cnt += 1;
                }
            }
        }
        overrides.reserve(stats.size());
        for (const auto & [id, st] : stats) {
            float v = logits[id] + st.bias_v;
            if (st.in_rep && apply_rep) {
                const float rp = std::max(1e-4f, sp.repeat_penalty);
                v = (v <= 0.0f) ? (v * rp) : (v / rp);
            }
            if (st.gen_cnt > 0) {
                v -= static_cast<float>(st.gen_cnt) * sp.frequency_penalty + sp.presence_penalty;
            }
            overrides.emplace_back(id, v);
        }
    }

    const size_t ov_n = overrides.size();
    if (is_greedy) {
        int32_t best = 0;
        float best_v = -1e30f;
        size_t oi = 0;
        for (int32_t i = 0; i < V; ++i) {
            float v = logits[i];
            if (oi < ov_n && overrides[oi].first == i) {
                v = overrides[oi++].second;
            }
            if (v > best_v) { best_v = v; best = i; }
        }
        return best;
    }

    // Top-K pre-filter then temperature + min-p + top-p nucleus sampling
    const int k_top = std::max(1, std::min(sp.top_k > 0 ? sp.top_k : 64, std::min(V, 1024)));
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(k_top) + 1);
    float min_kept = -1e30f;
    size_t oi = 0;
    for (int32_t i = 0; i < V; ++i) {
        float v = logits[i];
        if (oi < ov_n && overrides[oi].first == i) {
            v = overrides[oi++].second;
        }
        if (static_cast<int>(cand.size()) < k_top || v > min_kept) {
            cand.emplace_back(v, i);
            if (static_cast<int>(cand.size()) > k_top) {
                std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
                cand.resize(static_cast<size_t>(k_top));
                min_kept = cand.back().first;
            }
        }
    }
    std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    const float max_l = cand[0].first;
    const float inv_t = 1.0f / sp.temperature;
    float sum = 0.0f;
    for (auto & [v, id] : cand) {
        v = std::exp((v - max_l) * inv_t);
        sum += v;
    }
    // Min-P filter: keep candidates with p >= min_p * p_max (always preserving Top-1!)
    if (sp.min_p > 0.0f && sp.min_p < 1.0f && cand.size() > 1) {
        const float thresh = sp.min_p * cand[0].first;
        size_t keep_minp = 1;
        while (keep_minp < cand.size() && cand[keep_minp].first >= thresh) {
            ++keep_minp;
        }
        cand.resize(keep_minp);
        sum = 0.0f;
        for (const auto & [v, id] : cand) sum += v;
    }
    const float top_p = std::max(0.0f, std::min(1.0f, sp.top_p));
    float cum = 0.0f;
    size_t keep = cand.size();
    for (size_t i = 0; i < cand.size(); ++i) {
        cand[i].first /= sum;
        cum += cand[i].first;
        if (cum >= top_p && i > 0) { keep = i + 1; break; }
    }
    cand.resize(keep);
    float new_sum = 0.0f;
    for (const auto & [p, id] : cand) new_sum += p;
    std::uniform_real_distribution<float> dist(0.0f, new_sum);
    float r = dist(rng);
    float acc = 0.0f;
    for (const auto & [p, id] : cand) {
        acc += p;
        if (r <= acc) return id;
    }
    return cand.front().second;
}

// ============================================================================
// Minimal Loopback OpenAI HTTP/1.1 + SSE Server for Quanta
// ============================================================================

template <typename EngineT = Inkling2Engine>
class QuantaHttpServer {
public:
    QuantaHttpServer(EngineT & engine, const BpeTokenizer & tok,
                     std::string alias, int max_ctx, std::string api_key,
                     std::string slot_save_path = "",
                     Eagle3Drafter * eagle = nullptr,
                     ThreadPool * pool = nullptr,
                     int spec_k = 4,
                     float spec_min_p = 0.50f,
                     Qwen4MtpDrafter * q4_mtp = nullptr,
                     int lookup_max_t = 32,
                     Qwen4Dflash2Drafter * q4_df2 = nullptr,
                     float draft_conf = 0.35f,
                     bool spec_tree = false,
                     int tree_max_nodes = 12,
                     float tree_branch_thresh = 0.14f,
                     Qwen4Eagle3Drafter * q4_e3 = nullptr,
                     MiniCpm5DsparkDrafter * cpm_dspark = nullptr,
                     float selfspec_tau = 3.0f,
                     Qwen4Vision * q4_vision = nullptr,
                     int cpu_duty_pct = 100,
                     float thermal_cap_c = 0.0f,
                     std::string power_mode = "max",
                     KvTelemetryInfo kv_info = {},
                     std::string kv_cache_dir = "")
        : engine_(engine), tok_(tok), alias_(std::move(alias)),
          max_ctx_(max_ctx), api_key_(std::move(api_key)),
          slot_save_path_(std::move(slot_save_path)),
          eagle_(eagle), pool_(pool), spec_k_(spec_k), spec_min_p_(spec_min_p),
          q4_mtp_(q4_mtp), q4_df2_(q4_df2), q4_e3_(q4_e3), cpm_dspark_(cpm_dspark),
          q4_vision_(q4_vision), draft_conf_(draft_conf),
          spec_tree_(spec_tree), tree_max_nodes_(tree_max_nodes), tree_branch_thresh_(tree_branch_thresh),
          lookup_max_t_(lookup_max_t), selfspec_tau_(selfspec_tau),
          cpu_duty_pct_(std::clamp(cpu_duty_pct, 30, 100)),
          thermal_cap_c_(thermal_cap_c > 0.0f ? thermal_cap_c : 0.0f),
          power_mode_(normalize_power_mode(power_mode)),
          kv_info_(std::move(kv_info)),
          kv_cache_dir_(kv_cache_dir.empty() ? kv_disk_env_dir() : std::move(kv_cache_dir)),
          soc_name_(read_soc_name()),
          device_model_(read_device_model()),
          os_version_(read_os_version()),
          gpu_name_(read_gpu_name_fast()),
          rng_(std::random_device{}()) {
        // Prime non-blocking RAPL power baseline so /health and /tarkh/telemetry reply in <1ms
        (void)read_live_power_w(false);
    }

    void stop() {
        stop_flag_.store(true, std::memory_order_release);
        const int fd = listen_fd_.exchange(-1, std::memory_order_acq_rel);
        if (fd >= 0) {
            ::shutdown(fd, SHUT_RDWR);
            ::close(fd);
        }
        shutdown_active_clients();
    }

    void set_spec_auto(bool v) noexcept { spec_auto_ = v; }

    int bound_port() const { return bound_port_.load(std::memory_order_acquire); }

    int run(const std::string & host, int port, std::function<void(int)> on_listening = {}) {
        std::signal(SIGPIPE, SIG_IGN);
        stop_flag_.store(false, std::memory_order_release);
        int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) { std::perror("socket"); return 1; }
        int opt = 1;
        ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#if defined(SO_NOSIGPIPE)
        ::setsockopt(srv, SOL_SOCKET, SO_NOSIGPIPE, &opt, sizeof(opt));
#endif

        sockaddr_in addr {};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        addr.sin_addr.s_addr = (host == "0.0.0.0") ? htonl(INADDR_ANY) : htonl(INADDR_LOOPBACK);

        if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
            std::perror("bind");
            ::close(srv);
            return 1;
        }
        socklen_t alen = sizeof(addr);
        if (::getsockname(srv, reinterpret_cast<sockaddr *>(&addr), &alen) == 0) {
            port = static_cast<int>(ntohs(addr.sin_port));
        }
        if (::listen(srv, 16) < 0) {
            std::perror("listen");
            ::close(srv);
            return 1;
        }
        listen_fd_.store(srv, std::memory_order_release);
        bound_port_.store(port, std::memory_order_release);
        if (on_listening) on_listening(port);
        std::printf("quanta_core server listening on http://%s:%d (alias=%s ctx=%d)\n",
                    host.c_str(), port, alias_.c_str(), max_ctx_);
        std::fflush(stdout);

        while (!stop_flag_.load(std::memory_order_acquire)) {
            struct pollfd pfd { srv, POLLIN, 0 };
            const int pr = ::poll(&pfd, 1, 100);
            if (pr <= 0) continue;
            if (stop_flag_.load(std::memory_order_acquire)) break;
            int client = ::accept(srv, nullptr, nullptr);
            if (client < 0) continue;
            int one = 1;
            ::setsockopt(client, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
            ::setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
            // Wave 15: Lightweight per-connection dispatch so /health, OPTIONS, /v1/models & /props
            // reply in <1ms even while an inference stream holds infer_mu_!
            if (active_conns_.load(std::memory_order_acquire) >= 16) {
                send_json(client, 503, R"({"error":{"message":"Too many concurrent connections"}})");
                ::close(client);
                continue;
            }
            {
                std::lock_guard<std::mutex> clk(conns_mu_);
                if (stop_flag_.load(std::memory_order_acquire)) {
                    ::close(client);
                    break;
                }
                active_client_fds_.push_back(client);
                active_conns_.fetch_add(1, std::memory_order_acq_rel);
            }
            std::thread([this, client]() {
                try {
                    handle_client(client);
                } catch (...) {
                    // Never terminate detached connection worker on transient I/O or parse errors.
                }
                {
                    std::lock_guard<std::mutex> clk(conns_mu_);
                    auto it = std::find(active_client_fds_.begin(), active_client_fds_.end(), client);
                    if (it != active_client_fds_.end()) active_client_fds_.erase(it);
                    ::close(client);
                    active_conns_.fetch_sub(1, std::memory_order_acq_rel);
                }
                conns_cv_.notify_all();
            }).detach();
        }
        const int fd = listen_fd_.exchange(-1, std::memory_order_acq_rel);
        if (fd >= 0) ::close(fd);
        bound_port_.store(0, std::memory_order_release);
        shutdown_active_clients();
        // Wait cleanly until ALL in-flight handler threads have unwound so caller never destroys engine_ while in use!
        {
            std::unique_lock<std::mutex> clk(conns_mu_);
            conns_cv_.wait(clk, [&]() {
                return active_conns_.load(std::memory_order_acquire) == 0;
            });
        }
        return 0;
    }

    // Public static prompt formatter for /v1/chat/completions (also exercised directly by unit tests).
    static std::string format_chat_prompt(const BpeTokenizer & tok,
                                          const Json & req,
                                          bool & prefilled_text,
                                          std::vector<std::vector<uint8_t>> * out_images = nullptr,
                                          bool * out_image_error = nullptr) {
        std::string eff = "none";
        bool continue_final_message = false;
        if (const auto * kw = req.get("chat_template_kwargs")) {
            if (const auto * et = kw->get("enable_thinking")) {
                if (et->type == Json::Bool) eff = et->b ? "medium" : "none";
            }
            if (const auto * re = kw->get("reasoning_effort")) eff = re->as_str(eff);
            if (const auto * cfm = kw->get("continue_final_message"); cfm && cfm->type == Json::Bool) {
                continue_final_message = cfm->b;
            }
        }
        if (const auto * et = req.get("enable_thinking")) {
            if (et->type == Json::Bool) eff = et->b ? "medium" : "none";
        }
        if (const auto * re = req.get("reasoning_effort")) {
            if (re->type == Json::String && !re->str.empty()) eff = re->str;
        }
        if (const auto * cfm = req.get("continue_final_message"); cfm && cfm->type == Json::Bool) {
            continue_final_message = cfm->b;
        }
        const std::string eff_num = effort_to_num(eff);
        const bool zero_effort = (eff_num == "0");
        const bool is_qwen_chat = (tok.find_token("<|im_start|>") >= 0 &&
                                   tok.find_token("<|im_end|>") >= 0 &&
                                   tok.find_token("<|message_user|>") < 0);

        std::string tools_prompt;
        if (const auto * tools = req.get("tools"); tools && tools->type == Json::Array && !tools->arr.empty()) {
            tools_prompt = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
            for (const auto & t : tools->arr) {
                tools_prompt += json_stringify(t) + "\n";
            }
            tools_prompt += "</tools>\n\nFor each function call, return a json object with function name and arguments "
                            "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
                            "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
        }

        std::string prompt;
        if (is_qwen_chat) {
            bool has_sys = false;
            bool continued_assistant = false;
            bool continued_in_think = false;
            if (const auto * msgs = req.get("messages"); msgs && msgs->type == Json::Array) {
                for (const auto & m : msgs->arr) {
                    const auto * r = m.get("role");
                    if (r && r->as_str() == "system") { has_sys = true; break; }
                }
                if (!has_sys && !tools_prompt.empty()) {
                    prompt += "<|im_start|>system\nYou are a helpful assistant." + tools_prompt + "<|im_end|>\n";
                }
                bool injected_tools = !has_sys;
                for (size_t idx = 0; idx < msgs->arr.size(); ++idx) {
                    const auto & m = msgs->arr[idx];
                    const auto * r = m.get("role");
                    const std::string role = r ? r->as_str() : "user";
                    const auto * c = m.get("content");
                    std::string text = c ? extract_content_text(*c, out_images, out_image_error) : "";
                    if (role == "system" && !injected_tools && !tools_prompt.empty()) {
                        text += tools_prompt;
                        injected_tools = true;
                    }
                    if (role == "tool") {
                        prompt += "<|im_start|>user\n<tool_response>\n" + text + "\n</tool_response><|im_end|>\n";
                        continue;
                    }
                    if (role == "assistant") {
                        if (const auto * tcs = m.get("tool_calls"); tcs && tcs->type == Json::Array && !tcs->arr.empty()) {
                            for (const auto & tc : tcs->arr) {
                                const auto * fn = tc.get("function");
                                if (!fn) continue;
                                const std::string fn_name = fn->get("name") ? fn->get("name")->as_str() : "";
                                std::string fn_args = "{}";
                                if (const auto * ag = fn->get("arguments")) {
                                    fn_args = (ag->type == Json::String) ? ag->str : json_stringify(*ag);
                                }
                                if (!text.empty() && text.back() != '\n') text.push_back('\n');
                                text += "<tool_call>\n{\"name\": \"" + json_escape(fn_name) + "\", \"arguments\": " + fn_args + "}\n</tool_call>";
                            }
                        }
                    }
                    const bool is_last_continue = continue_final_message &&
                                                  (idx + 1 == msgs->arr.size()) &&
                                                  (role == "assistant");
                    if (is_last_continue) {
                        std::string rc_str;
                        if (const auto * rc = m.get("reasoning_content"); rc && rc->type == Json::String) {
                            rc_str = rc->str;
                        }
                        const size_t open_think_pos = text.rfind("<think>");
                        const size_t close_think_pos = text.rfind("</think>");
                        continued_in_think = (open_think_pos != std::string::npos) &&
                                             (close_think_pos == std::string::npos || close_think_pos < open_think_pos);
                        if constexpr (std::is_same_v<EngineT, MiniCpm5Engine> ||
                                      std::is_same_v<EngineT, NanbeigeEngine> ||
                                      std::is_same_v<EngineT, Qwen4ExpEngine>) {
                            if (!rc_str.empty()) {
                                prompt += "<|im_start|>assistant\n<think>\n" + rc_str + "\n</think>\n\n" + text;
                            } else if (text.find("<think>") == std::string::npos &&
                                       text.find("</think>") == std::string::npos) {
                                prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + text;
                            } else {
                                prompt += "<|im_start|>assistant\n" + text;
                            }
                        } else {
                            if (tok.find_token("<think>") >= 0) {
                                if (!rc_str.empty()) {
                                    prompt += "<|im_start|>assistant\n<think>" + rc_str + "</think>" + text;
                                } else if (text.find("<think>") == std::string::npos &&
                                           text.find("</think>") == std::string::npos) {
                                    prompt += "<|im_start|>assistant\n<think></think>" + text;
                                } else {
                                    prompt += "<|im_start|>assistant\n" + text;
                                }
                            } else {
                                prompt += "<|im_start|>assistant\n" + text;
                            }
                        }
                        continued_assistant = true;
                        continue;
                    }
                    if constexpr (std::is_same_v<EngineT, MiniCpm5Engine> || std::is_same_v<EngineT, NanbeigeEngine>) {
                        if (role == "assistant") {
                            std::string rc_str;
                            if (const auto * rc = m.get("reasoning_content"); rc && rc->type == Json::String) {
                                rc_str = rc->str;
                            }
                            if (!rc_str.empty()) {
                                prompt += "<|im_start|>assistant\n<think>\n" + rc_str + "\n</think>\n\n" + text + "<|im_end|>\n";
                            } else if (text.find("<think>") == std::string::npos && text.find("</think>") == std::string::npos) {
                                prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + text + "<|im_end|>\n";
                            } else {
                                prompt += "<|im_start|>assistant\n" + text + "<|im_end|>\n";
                            }
                            continue;
                        }
                    }
                    prompt += "<|im_start|>" + role + "\n" + text + "<|im_end|>\n";
                }
            }
            if (continued_assistant) {
                prefilled_text = !continued_in_think;
                return prompt;
            }
            if constexpr (std::is_same_v<EngineT, MiniCpm5Engine> || std::is_same_v<EngineT, NanbeigeEngine> || std::is_same_v<EngineT, Qwen4ExpEngine>) {
                if (zero_effort) {
                    prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
                    prefilled_text = true;
                } else {
                    prompt += "<|im_start|>assistant\n<think>\n";
                    prefilled_text = false;
                }
            } else {
                prompt += "<|im_start|>assistant\n<think>";
                if (zero_effort) {
                    prompt += "</think>";
                    prefilled_text = true;
                } else {
                    prefilled_text = false;
                }
            }
            return prompt;
        }

        bool effort_emitted = false;
        auto emit_effort = [&]() {
            prompt += "<|message_system|><|content_text|>Thinking effort level: ";
            prompt += eff_num;
            prompt += "<|end_message|>";
            effort_emitted = true;
        };

        bool continued_assistant = false;
        if (const auto * msgs = req.get("messages"); msgs && msgs->type == Json::Array) {
            for (size_t idx = 0; idx < msgs->arr.size(); ++idx) {
                const auto & m = msgs->arr[idx];
                const auto * r = m.get("role");
                const std::string role = r ? r->as_str() : "user";
                if (!effort_emitted && role != "system") emit_effort();
                std::string rtok = "<|message_user|>";
                if (role == "assistant") rtok = "<|message_model|>";
                else if (role == "system") rtok = "<|message_system|>";
                else if (role == "tool") rtok = "<|message_tool|>";

                if (role == "assistant") {
                    if (const auto * rc = m.get("reasoning_content"); rc && rc->type == Json::String && !rc->str.empty()) {
                        prompt += rtok + "<|content_thinking|>" + rc->str + "<|end_message|>";
                    }
                }
                const auto * c = m.get("content");
                std::string text = c ? extract_content_text(*c) : "";
                const bool is_last_continue = continue_final_message &&
                                              (idx + 1 == msgs->arr.size()) &&
                                              (role == "assistant");
                if (is_last_continue) {
                    prompt += rtok + "<|content_text|>" + text;
                    continued_assistant = true;
                } else {
                    prompt += rtok + "<|content_text|>" + text + "<|end_message|>";
                    if (role == "assistant") {
                        prompt += "<|content_model_end_sampling|>";
                    }
                }
            }
        }
        if (!effort_emitted) emit_effort();
        if (continued_assistant) {
            prefilled_text = true;
        } else {
            prefilled_text = zero_effort;
            if (zero_effort) {
                prompt += "<|message_model|><|content_text|>";
            }
        }
        return prompt;
    }

private:
    EngineT & engine_;
    const BpeTokenizer & tok_;
    std::string alias_;
    int max_ctx_;
    std::string api_key_;
    std::string slot_save_path_;
    Eagle3Drafter * eagle_ = nullptr;
    ThreadPool * pool_ = nullptr;
    int spec_k_ = 4;
    float spec_min_p_ = 0.50f;
    Qwen4MtpDrafter * q4_mtp_ = nullptr;
    Qwen4Dflash2Drafter * q4_df2_ = nullptr;
    Qwen4Eagle3Drafter * q4_e3_ = nullptr;
    MiniCpm5DsparkDrafter * cpm_dspark_ = nullptr;
    Qwen4Vision * q4_vision_ = nullptr;
    float draft_conf_ = 0.35f;
    bool spec_tree_ = false;
    int tree_max_nodes_ = 12;
    float tree_branch_thresh_ = 0.14f;
    int lookup_max_t_ = 32;
    float selfspec_tau_ = 3.0f;
    bool spec_auto_ = false;
    int cpu_duty_pct_ = 100;
    float thermal_cap_c_ = 0.0f;
    std::string power_mode_ = "max";
    KvTelemetryInfo kv_info_;
    std::string kv_cache_dir_;
    size_t last_disk_kv_saved_len_ = 0;
    bool last_disk_restore_exact_logits_ = false;
    std::string soc_name_;
    std::string device_model_;
    std::string os_version_;
    std::string gpu_name_;
    SuffixDrafterV5 suffix_;
    PromptLookup prompt_lookup_;
    std::mt19937_64 rng_;
    std::atomic<int> telemetry_kv_used_{0};
    std::atomic<int64_t> telemetry_spec_accepted_{0};
    std::atomic<int64_t> telemetry_spec_drafted_{0};
    std::atomic<int64_t> telemetry_spec_rounds_{0};
    std::atomic<int64_t> telemetry_last_majflt_decode_{0};
    std::atomic<int> telemetry_last_prefix_hit_x10_{-1};
    std::atomic<int> telemetry_last_pp_x100_{0};
    std::atomic<int> telemetry_last_tg_x100_{0};
    std::vector<int32_t> cached_ids_;
    std::vector<int32_t> draft_cached_ids_;
    uint64_t cached_media_hash_ = 0;

    const char * active_spec_mode() const noexcept {
        if (spec_k_ <= 0) return "none";
        if ((q4_e3_ && q4_e3_->loaded()) || (eagle_ && eagle_->loaded())) return "EAGLE-3";
        if (q4_df2_ && q4_df2_->loaded()) return "DFlash-2";
        if (q4_mtp_ && q4_mtp_->loaded()) return "MTP";
        if (cpm_dspark_ && cpm_dspark_->loaded()) return "DSpark";
        return "none";
    }

    bool vision_enabled() const {
        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
            return q4_vision_ != nullptr && q4_vision_->loaded();
        } else {
            return false;
        }
    }
    // v1.3: Lightweight in-RAM Recurrent Prefix Checkpoints for Qwen4ExpEngine (~33 MiB/slot on ARM64 FP16).
    // Slot 1 (`q4_prompt_ckpt_`) captures state right after `<|im_start|>` before `<think>`, giving 10x-30x
    // faster multi-turn TTFT when `<think>` is stripped. Slot 2 (`q4_sys_ckpt_`, enabled on >=8 GB RAM)
    // captures the end of a long system prompt (`>=64` tokens) so new chats with the same OpenCode/Cline
    // system prompt skip full prefill in ~2 ms!
    Qwen4ExpEngine::PrefixCheckpoint q4_prompt_ckpt_;
    Qwen4ExpEngine::PrefixCheckpoint q4_sys_ckpt_;
    Qwen4Eagle3Drafter::Checkpoint q4_prompt_e3_ckpt_;
    Qwen4Eagle3Drafter::Checkpoint q4_sys_e3_ckpt_;
    std::vector<float> q4_prompt_mtp_hc_;
    std::vector<float> q4_sys_mtp_hc_;
    std::vector<float> q4_cur_mtp_hc_;
    std::atomic<bool> stop_flag_{false};

    void clear_q4_checkpoints() {
        q4_prompt_ckpt_.clear();
        q4_sys_ckpt_.clear();
        q4_prompt_e3_ckpt_.clear();
        q4_sys_e3_ckpt_.clear();
        q4_prompt_mtp_hc_.clear();
        q4_sys_mtp_hc_.clear();
        q4_cur_mtp_hc_.clear();
    }
    std::atomic<int> listen_fd_{-1};
    std::atomic<int> bound_port_{0};
    std::atomic<int> active_conns_{0};
    std::mutex conns_mu_;
    std::condition_variable conns_cv_;
    std::vector<int> active_client_fds_;
    std::mutex infer_mu_;

    void shutdown_active_clients() {
        std::lock_guard<std::mutex> clk(conns_mu_);
        for (int cfd : active_client_fds_) {
            if (cfd >= 0) ::shutdown(cfd, SHUT_RDWR);
        }
    }

    static bool is_safe_filename(const std::string & name) {
        if (name.empty() || name.size() > 200) return false;
        if (name == "." || name == "..") return false;
        for (char c : name) {
            if (c == '/' || c == '\\' || c == '\0') return false;
        }
        return name.find("..") == std::string::npos;
    }

    static bool send_all(int fd, const char * data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
            if (n <= 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    }
    static bool send_str(int fd, const std::string & s) {
        return send_all(fd, s.data(), s.size());
    }
    static void send_cors_preflight(int fd) {
        const std::string resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Access-Control-Max-Age: 86400\r\n"
            "Content-Length: 0\r\n"
            "Connection: close\r\n\r\n";
        send_str(fd, resp);
    }
    static void send_json(int fd, int status, const std::string & body) {
        const char * reason = status == 200 ? "OK"
            : (status == 401 ? "Unauthorized"
            : (status == 404 ? "Not Found"
            : (status == 503 ? "Service Unavailable" : "Bad Request")));
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
            << "Content-Type: application/json; charset=utf-8\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        send_str(fd, oss.str());
    }

    static bool read_http_request(int fd, std::string & method, std::string & target,
                                  std::map<std::string, std::string> & headers, std::string & body) {
        std::string raw;
        char buf[4096];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) return false;
            raw.append(buf, static_cast<size_t>(n));
            hdr_end = raw.find("\r\n\r\n");
            if (raw.size() > 1024 * 1024) return false;
        }
        std::istringstream iss(raw.substr(0, hdr_end));
        std::string line;
        if (!std::getline(iss, line)) return false;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        {
            std::istringstream ls(line);
            ls >> method >> target;
        }
        size_t content_len = 0;
        bool is_chunked = false;
        bool expect_continue = false;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string k = line.substr(0, colon);
            for (char & ch : k) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            std::string v = line.substr(colon + 1);
            size_t vs = v.find_first_not_of(" \t");
            v = (vs == std::string::npos) ? "" : v.substr(vs);
            headers[k] = v;
            if (k == "content-length") content_len = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
            if (k == "transfer-encoding") {
                std::string vl = v;
                for (char & ch : vl) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) is_chunked = true;
            }
            if (k == "expect") {
                std::string vl = v;
                for (char & ch : vl) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
                if (vl.find("100-continue") != std::string::npos) expect_continue = true;
            }
        }
        if (expect_continue) {
            send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n");
        }
        std::string rem = raw.substr(hdr_end + 4);
        if (is_chunked) {
            body.clear();
            auto ensure_bytes = [&](size_t need) -> bool {
                while (rem.size() < need) {
                    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                    if (n <= 0) return false;
                    rem.append(buf, static_cast<size_t>(n));
                    if (body.size() + rem.size() > 32u * 1024u * 1024u) return false;
                }
                return true;
            };
            while (true) {
                size_t crlf = std::string::npos;
                while ((crlf = rem.find("\r\n")) == std::string::npos) {
                    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                    if (n <= 0) return false;
                    rem.append(buf, static_cast<size_t>(n));
                    if (rem.size() > 64 * 1024) return false;
                }
                std::string sz_str = rem.substr(0, crlf);
                auto semi = sz_str.find(';');
                if (semi != std::string::npos) sz_str.resize(semi);
                size_t chunk_sz = static_cast<size_t>(std::strtoull(sz_str.c_str(), nullptr, 16));
                rem.erase(0, crlf + 2);
                if (chunk_sz == 0) break;
                if (body.size() + chunk_sz > 32u * 1024u * 1024u) return false;
                if (!ensure_bytes(chunk_sz + 2)) return false;
                body.append(rem, 0, chunk_sz);
                rem.erase(0, chunk_sz + 2);
            }
            return true;
        }
        if (content_len > 64u * 1024u * 1024u) return false;
        body = std::move(rem);
        while (body.size() < content_len) {
            ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), content_len - body.size()), 0);
            if (n <= 0) return false;
            body.append(buf, static_cast<size_t>(n));
        }
        return true;
    }

    bool authorized(const std::map<std::string, std::string> & headers) const {
        if (api_key_.empty()) return true;
        auto it = headers.find("authorization");
        if (it == headers.end()) return false;
        return it->second == ("Bearer " + api_key_);
    }

    static std::string effort_to_num(const std::string & eff) {
        if (eff == "none" || eff == "0" || eff == "0.0") return "0";
        if (eff == "minimal") return "0.1";
        if (eff == "low") return "0.2";
        if (eff == "medium") return "0.7";
        if (eff == "high") return "0.9";
        if (eff == "xhigh" || eff == "max") return "0.99";
        return "0.7";
    }

    static constexpr const char * kImgSlotMarker = "\x1DQUANTA_IMG_SLOT\x1D";

    static uint64_t hash_media_bytes(const std::vector<std::vector<uint8_t>> & imgs) {
        if (imgs.empty()) return 0;
        uint64_t h = 14695981039346656037ULL;
        for (const auto & v : imgs) {
            const uint64_t sz = static_cast<uint64_t>(v.size());
            h ^= sz;
            h *= 1099511628211ULL;
            for (uint8_t b : v) {
                h ^= static_cast<uint64_t>(b);
                h *= 1099511628211ULL;
            }
        }
        return h ? h : 1ULL;
    }

    static std::string extract_content_text(const Json & content,
                                            std::vector<std::vector<uint8_t>> * out_images = nullptr,
                                            bool * out_image_error = nullptr) {
        if (content.type == Json::String) return content.str;
        if (content.type == Json::Array) {
            std::string out;
            for (const auto & part : content.arr) {
                if (part.type == Json::String) {
                    out += part.str;
                } else if (part.type == Json::Object) {
                    const std::string ptype = part.get("type") ? part.get("type")->as_str() : "";
                    if (ptype == "image_url" || ptype == "image") {
                        std::string url;
                        if (const auto * iu = part.get("image_url")) {
                            if (iu->type == Json::Object) {
                                if (const auto * u = iu->get("url")) url = u->as_str();
                            } else if (iu->type == Json::String) {
                                url = iu->str;
                            }
                        } else if (const auto * u = part.get("url")) {
                            url = u->as_str();
                        }
                        if (out_images && !url.empty()) {
                            std::vector<uint8_t> bytes;
                            if (decode_image_data_uri(url, bytes)) {
                                out_images->push_back(std::move(bytes));
                                out += "<|vision_start|>";
                                out += kImgSlotMarker;
                                out += "<|vision_end|>";
                            } else if (out_image_error) {
                                *out_image_error = true;
                            }
                        }
                    } else if (const auto * t = part.get("text")) {
                        out += t->as_str();
                    }
                }
            }
            return out;
        }
        return "";
    }

    std::string format_inkling_prompt(const Json & req, bool & prefilled_text,
                                      std::vector<std::vector<uint8_t>> * out_images = nullptr,
                                      bool * out_image_error = nullptr) const {
        return format_chat_prompt(tok_, req, prefilled_text, out_images, out_image_error);
    }

    static SamplingParams parse_sampling_params(const Json & req, float default_temp) {
        return parse_sampling_params_json(req, default_temp);
    }

    KvDiskSaveResult try_save_kv_disk(const char * reason, bool force = false) {
        KvDiskSaveResult res;
        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine> || std::is_same_v<EngineT, MiniCpm5Engine>) {
            if (kv_cache_dir_.empty() || cached_ids_.empty()) return res;
            if (engine_.pos() != static_cast<int>(cached_ids_.size())) return res;
            if (!force && cached_ids_.size() < kv_disk_min_tokens()) return res;
            res = engine_.save_kv_disk_cache(kv_cache_dir_, cached_ids_, cached_media_hash_);
            if (res.ok) {
                last_disk_kv_saved_len_ = res.saved_tokens;
                std::fprintf(stderr, "[kv-disk] saved %zu tokens in %.1f ms (%.1f MiB) [%s]\n",
                             res.saved_tokens, res.elapsed_ms,
                             static_cast<double>(res.file_bytes) / 1048576.0,
                             reason ? reason : "auto");
                std::fflush(stderr);
            }
        } else {
            (void)reason;
            (void)force;
        }
        return res;
    }

    // Reuse exact prefix KV cache across all engines, PLUS bit-exact Partial Prefix LCP KV truncation
    // on pure-attention MiniCpm5Engine, lightweight in-RAM Recurrent Prefix Checkpoints on Qwen4ExpEngine,
    // AND persistent disk `.kvcache` cold-start prefix restore when `--kv-cache-dir` is enabled!
    size_t prepare_prompt_kv_cache(const std::vector<int32_t> & prompt_ids, bool allow_cache,
                                   uint64_t media_hash = 0, size_t first_image_pos = std::string::npos) {
        last_disk_restore_exact_logits_ = false;
        const bool same_media = (media_hash == cached_media_hash_);
        size_t ram_n = 0;
        bool ram_hit = false;
        if (allow_cache &&
            !cached_ids_.empty() &&
            engine_.pos() == static_cast<int>(cached_ids_.size())) {
            const size_t lim = std::min(cached_ids_.size(), prompt_ids.size());
            size_t lcp = 0;
            while (lcp < lim && cached_ids_[lcp] == prompt_ids[lcp]) ++lcp;
            // Always evaluate at least 1 trailing token so logits_ & last_hidden_ are exact for prompt_ids.back().
            if (lcp == prompt_ids.size() && lcp > 0) --lcp;

            if (lcp == cached_ids_.size() && prompt_ids.size() > cached_ids_.size() &&
                (same_media || (cached_media_hash_ == 0 && first_image_pos >= cached_ids_.size()))) {
                ram_n = lcp;
                ram_hit = true;
            } else if constexpr (std::is_same_v<EngineT, MiniCpm5Engine> || std::is_same_v<EngineT, NanbeigeEngine>) {
                if (lcp >= 16 && same_media) {
                    engine_.truncate_pos(static_cast<int>(lcp));
                    cached_ids_.resize(lcp);
                    suffix_.reset(); // Drop stale suffix table indices beyond lcp!
                    prompt_lookup_.reset_index();
                    ram_n = lcp;
                    ram_hit = true;
                }
            }
            if (!ram_hit) {
                if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                    auto ckpt_matches = [&](const Qwen4ExpEngine::PrefixCheckpoint & ck) -> bool {
                        if (!ck.valid()) return false;
                        const size_t p = static_cast<size_t>(ck.pos);
                        if (p < 16 || p >= prompt_ids.size() || p > cached_ids_.size()) return false;
                        const uint64_t expected_mh = (first_image_pos >= p) ? 0ULL : media_hash;
                        if (ck.media_hash != expected_mh) return false;
                        // Full-attention KV slots [0..p-1] are guaranteed untouched iff cached_ids_[0..p-1] == ck.tokens!
                        return std::equal(ck.tokens.begin(), ck.tokens.end(), cached_ids_.begin()) &&
                               std::equal(ck.tokens.begin(), ck.tokens.end(), prompt_ids.begin());
                    };
                    const Qwen4ExpEngine::PrefixCheckpoint * best = nullptr;
                    const Qwen4Eagle3Drafter::Checkpoint * best_e3 = nullptr;
                    const std::vector<float> * best_mtp_hc = nullptr;
                    if (ckpt_matches(q4_prompt_ckpt_)) {
                        best = &q4_prompt_ckpt_;
                        best_e3 = &q4_prompt_e3_ckpt_;
                        best_mtp_hc = &q4_prompt_mtp_hc_;
                    }
                    if (ckpt_matches(q4_sys_ckpt_) && (!best || q4_sys_ckpt_.pos > best->pos)) {
                        best = &q4_sys_ckpt_;
                        best_e3 = &q4_sys_e3_ckpt_;
                        best_mtp_hc = &q4_sys_mtp_hc_;
                    }
                    if (best) {
                        const size_t p = static_cast<size_t>(best->pos);
                        engine_.restore_prefix_checkpoint(*best);
                        cached_ids_.resize(p);
                        cached_media_hash_ = best->media_hash;
                        if (best_mtp_hc && !best_mtp_hc->empty()) q4_cur_mtp_hc_ = *best_mtp_hc;
                        else q4_cur_mtp_hc_.clear();
                        suffix_.reset();
                        prompt_lookup_.reset_index();
                        if (q4_e3_ && q4_e3_->loaded() && best_e3) {
                            q4_e3_->restore_checkpoint(*best_e3);
                        }
                        ram_n = p;
                        ram_hit = true;
                    }
                }
            }
        }

        // Persistent Disk KV Prefix Cache lookup when current RAM KV is empty or shorter than a saved .kvcache
        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine> || std::is_same_v<EngineT, MiniCpm5Engine>) {
            if (allow_cache && !kv_cache_dir_.empty()) {
                const size_t min_toks = kv_disk_min_tokens();
                if (prompt_ids.size() >= min_toks && ram_n < prompt_ids.size()) {
                    std::vector<int32_t> disk_ids;
                    const auto dres = engine_.restore_kv_disk_cache(
                        kv_cache_dir_, prompt_ids, min_toks, ram_n, disk_ids, media_hash);
                    if (dres.ok) {
                        cached_ids_ = std::move(disk_ids);
                        cached_media_hash_ = media_hash;
                        clear_q4_checkpoints();
                        suffix_.reset();
                        prompt_lookup_.reset_index();
                        if (q4_df2_ && q4_df2_->loaded()) q4_df2_->reset();
                        if (q4_e3_ && q4_e3_->loaded()) q4_e3_->reset();
                        if (q4_mtp_ && q4_mtp_->loaded()) q4_mtp_->reset();
                        if (cpm_dspark_ && cpm_dspark_->loaded()) cpm_dspark_->reset();
                        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                            q4_cur_mtp_hc_ = engine_.last_res_hc();
                        }
                        last_disk_kv_saved_len_ = dres.restored_tokens;
                        last_disk_restore_exact_logits_ = dres.exact_logits_restored;
                        telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
                        return dres.restored_tokens;
                    }
                }
            }
        }

        if (ram_hit) return ram_n;

        engine_.reset_state();
        cached_ids_.clear();
        cached_media_hash_ = 0;
        clear_q4_checkpoints();
        suffix_.reset();
        prompt_lookup_.reset_index();
        last_disk_kv_saved_len_ = 0;
        if (eagle_) eagle_->reset();
        return 0;
    }

    int32_t sample_from(const std::vector<float> & logits, const SamplingParams & sp,
                        const std::map<int32_t, float> & bias,
                        const std::vector<int32_t> & recent_toks, int gen_start_idx,
                        std::mt19937_64 & rng) const {
        return sample_logits(logits.data(), engine_.config().n_vocab, sp, bias,
                             recent_toks.empty() ? nullptr : recent_toks.data(),
                             static_cast<int>(recent_toks.size()), gen_start_idx, rng);
    }

    int32_t sample_token(const SamplingParams & sp, const std::map<int32_t, float> & bias,
                         const std::vector<int32_t> & recent_toks, int gen_start_idx,
                         std::mt19937_64 & rng) const {
        return sample_from(engine_.logits(), sp, bias, recent_toks, gen_start_idx, rng);
    }

    // Split complete UTF-8 prefix from any trailing incomplete multi-byte sequence
    static std::string extract_valid_utf8(std::string & pending) {
        size_t n = pending.size();
        if (n == 0) return "";
        size_t cut = n;
        // Check last up to 3 bytes for an incomplete UTF-8 lead byte
        for (size_t back = 1; back <= 3 && back <= n; ++back) {
            unsigned char b = static_cast<unsigned char>(pending[n - back]);
            if ((b & 0xC0) == 0x80) continue; // continuation byte
            size_t expected = 1;
            if ((b & 0xE0) == 0xC0) expected = 2;
            else if ((b & 0xF0) == 0xE0) expected = 3;
            else if ((b & 0xF8) == 0xF0) expected = 4;
            if (back < expected) cut = n - back;
            break;
        }
        std::string ready = pending.substr(0, cut);
        pending.erase(0, cut);
        return ready;
    }

    void handle_completion(int fd, const std::string & body) {
        Json req;
        JsonParser parser(body);
        if (!parser.parse(req) || req.type != Json::Object) {
            send_json(fd, 400, R"({"error":{"message":"Invalid JSON body"}})");
            return;
        }

        std::vector<int32_t> prompt_ids;
        if (const auto * p = req.get("prompt")) {
            if (p->type == Json::Array) {
                prompt_ids.reserve(p->arr.size());
                for (const auto & item : p->arr) {
                    prompt_ids.push_back(static_cast<int32_t>(item.as_num(0)));
                }
            } else if (p->type == Json::String) {
                prompt_ids = tok_.encode(p->str, true);
            }
        }
        if (prompt_ids.empty()) {
            send_json(fd, 400, R"({"error":{"message":"Empty prompt"}})");
            return;
        }

        int n_predict = static_cast<int>(req.get("n_predict")
            ? req.get("n_predict")->as_num(64)
            : (req.get("max_tokens") ? req.get("max_tokens")->as_num(64) : 64));
        if (n_predict < 1) n_predict = 1;
        const bool cache_prompt = req.get("cache_prompt") ? req.get("cache_prompt")->as_bool(true) : true;
        const bool ignore_eos = req.get("ignore_eos") ? req.get("ignore_eos")->as_bool(false) : false;
        const SamplingParams sp = parse_sampling_params(req, 0.0f);
        std::mt19937_64 local_rng(sp.seed);
        std::mt19937_64 & req_rng = sp.has_seed ? local_rng : rng_;

        if (static_cast<int>(prompt_ids.size()) + n_predict > max_ctx_) {
            send_json(fd, 400, R"({"error":{"message":"Prompt + n_predict exceeds loaded context size"}})");
            return;
        }

        const size_t cache_n = prepare_prompt_kv_cache(prompt_ids, cache_prompt);

        using Clock = std::chrono::steady_clock;
        auto tp0 = Clock::now();
        const size_t total_prompt = prompt_ids.size();
        // Match CLI B=512 MoE prefill chunking (qwen4exp.hpp & minicpm5.hpp guard low-RAM internally!)
        // Eliminates 8x excess MoE weight sweeps on MiniCPM5 (B=64 -> 141 sweeps vs B=512 -> 18 sweeps @ 9K!).
        constexpr size_t kPrefillChunk =
            (std::is_same_v<EngineT, Qwen4ExpEngine> || std::is_same_v<EngineT, MiniCpm5Engine>) ? 512 : 64;
        for (size_t i = cache_n; i < total_prompt; ) {
            if (stop_flag_.load(std::memory_order_acquire)) return;
            const size_t chunk = std::min(kPrefillChunk, total_prompt - i);
            const bool is_last_chunk = (i + chunk == total_prompt);
            engine_.step_batch(prompt_ids.data() + i, static_cast<int>(chunk),
                               is_last_chunk ? static_cast<int>(chunk - 1) : static_cast<int>(chunk));
            for (size_t j = 0; j < chunk; ++j) cached_ids_.push_back(prompt_ids[i + j]);
            i += chunk;
        }
        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
            if (cache_prompt && total_prompt >= 16) {
                engine_.save_prefix_checkpoint(q4_prompt_ckpt_, cached_ids_);
                q4_prompt_e3_ckpt_.clear();
            }
        }
        if (cache_prompt && !kv_cache_dir_.empty()) {
            const size_t min_toks = kv_disk_min_tokens();
            if ((total_prompt >= 4096 && total_prompt > cache_n) ||
                (total_prompt >= min_toks && total_prompt - cache_n >= min_toks)) {
                try_save_kv_disk("prefill");
            }
        }
        auto tp1 = Clock::now();
        const double prompt_ms = std::max(0.001, std::chrono::duration<double, std::milli>(tp1 - tp0).count());
        const size_t prompt_eval_n = total_prompt - cache_n;
        const double prompt_tps = (prompt_eval_n > 0) ? (prompt_eval_n / (prompt_ms / 1000.0)) : 0.0;

        const std::map<int32_t, float> no_bias;
        const bool sp_greedy = (sp.temperature <= 1e-5f);
        std::vector<int32_t> recent_toks;
        if (sp.has_penalties(sp_greedy)) {
            const size_t tail_keep = (sp.repeat_last_n < 0)
                ? prompt_ids.size()
                : std::min<size_t>(prompt_ids.size(), static_cast<size_t>(std::max(0, sp.repeat_last_n)));
            recent_toks.assign(prompt_ids.end() - static_cast<std::ptrdiff_t>(tail_keep), prompt_ids.end());
            recent_toks.reserve(recent_toks.size() + static_cast<size_t>(n_predict));
        }
        const int gen_start_idx = static_cast<int>(recent_toks.size());

        const int32_t eos_id = tok_.eos_id();
        const int32_t end_s_id = tok_.find_token("</s>");
        const int32_t endoftext_id = tok_.find_token("<|endoftext|>");
        const int32_t model_end_samp = tok_.find_token("<|content_model_end_sampling|>");
        const int32_t im_end_id = tok_.find_token("<|im_end|>");
        const int32_t eot_id = tok_.find_token("<|eot_id|>");
        // On Inkling-2 (which has <|content_model_end_sampling|>), <|end_message|> separates
        // <|content_thinking|> from <|content_xml|>/<|content_text|> and must NOT terminate early!
        const int32_t end_msg = (model_end_samp >= 0) ? -1 : tok_.find_token("<|end_message|>");
        std::string content;
        int predicted_n = 0;

        PowerGovernor gov(cpu_duty_pct_, thermal_cap_c_, pool_);
        auto tg0 = Clock::now();
        int32_t next_id = sample_token(sp, no_bias, recent_toks, gen_start_idx, req_rng);
        while (!stop_flag_.load(std::memory_order_acquire) && predicted_n < n_predict && engine_.pos() < max_ctx_ - 1) {
            if (!ignore_eos && (next_id == eos_id ||
                                (end_s_id >= 0 && next_id == end_s_id) ||
                                (endoftext_id >= 0 && next_id == endoftext_id) ||
                                (model_end_samp >= 0 && next_id == model_end_samp) ||
                                (im_end_id >= 0 && next_id == im_end_id) ||
                                (eot_id >= 0 && next_id == eot_id) ||
                                (end_msg >= 0 && next_id == end_msg))) {
                break;
            }
            ++predicted_n;
            if (sp.has_penalties(sp_greedy)) recent_toks.push_back(next_id);
            content += tok_.decode_piece(next_id);
            if (predicted_n >= n_predict || engine_.pos() >= max_ctx_ - 1) break;
            gov.begin_step();
            engine_.step(next_id, true);
            gov.end_step();
            telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
            cached_ids_.push_back(next_id);
            next_id = sample_token(sp, no_bias, recent_toks, gen_start_idx, req_rng);
        }
        auto tg1 = Clock::now();
        const double predicted_ms = std::max(0.001, std::chrono::duration<double, std::milli>(tg1 - tg0).count());
        const double predicted_tps = (predicted_n > 0) ? (predicted_n / (predicted_ms / 1000.0)) : 0.0;
        telemetry_last_pp_x100_.store(static_cast<int>(prompt_tps * 100.0), std::memory_order_relaxed);
        telemetry_last_tg_x100_.store(static_cast<int>(predicted_tps * 100.0), std::memory_order_relaxed);

        if (!cache_prompt) {
            engine_.reset_state();
            cached_ids_.clear();
            suffix_.reset();
            prompt_lookup_.reset_index();
            if (eagle_) eagle_->reset();
        }
        telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);

        std::ostringstream oss;
        oss << "{\"content\":\"" << json_escape(content) << "\","
            << "\"timings\":{"
            << "\"prompt_n\":" << prompt_eval_n << ","
            << "\"prompt_ms\":" << prompt_ms << ","
            << "\"prompt_per_second\":" << prompt_tps << ","
            << "\"cache_n\":" << cache_n << ","
            << "\"predicted_n\":" << predicted_n << ","
            << "\"predicted_ms\":" << predicted_ms << ","
            << "\"predicted_per_second\":" << predicted_tps
            << "}}";
        send_json(fd, 200, oss.str());
    }

    void handle_chat_completions(int fd, const std::string & body) {
        Json req;
        JsonParser parser(body);
        if (!parser.parse(req) || req.type != Json::Object) {
            send_json(fd, 400, R"({"error":{"message":"Invalid JSON body"}})");
            return;
        }

        const bool stream = req.get("stream") ? req.get("stream")->as_bool(false) : false;
        const bool return_progress = req.get("return_progress") ? req.get("return_progress")->as_bool(false) : false;
        const SamplingParams sp = parse_sampling_params(req, 0.7f);
        std::mt19937_64 local_rng(sp.seed);
        std::mt19937_64 & req_rng = sp.has_seed ? local_rng : rng_;
        const int default_max_tok = std::max(512, std::min(4096, max_ctx_ / 2));
        int max_tokens = default_max_tok;
        if (const auto * mct = req.get("max_completion_tokens"); mct && mct->type == Json::Number) {
            max_tokens = static_cast<int>(mct->as_num(default_max_tok));
        } else if (const auto * mt = req.get("max_tokens"); mt && mt->type == Json::Number) {
            max_tokens = static_cast<int>(mt->as_num(default_max_tok));
        }
        if (max_tokens < 1) max_tokens = 1;

        std::map<int32_t, float> logit_bias;
        if (const auto * lb = req.get("logit_bias"); lb && lb->type == Json::Object) {
            for (const auto & [k, v] : lb->obj) {
                logit_bias[std::atoi(k.c_str())] = static_cast<float>(v.as_num(0.0));
            }
        }

        bool prefilled_text = false;
        std::vector<std::vector<uint8_t>> raw_images;
        bool image_parse_error = false;
        const std::string prompt = format_inkling_prompt(req, prefilled_text, &raw_images, &image_parse_error);
        if (image_parse_error) {
            send_json(fd, 400, R"json({"error":{"message":"Invalid or unsupported image_url (expected data:image/...;base64,...)"}})json");
            return;
        }
        std::vector<int32_t> prompt_ids;
        std::vector<Qwen4EncodedImage> encoded_images;
        std::vector<Qwen4ExpEngine::ImageSpan> mm_spans;
        uint64_t media_hash = 0;
        size_t first_image_pos = std::string::npos;

        if (!raw_images.empty()) {
            if (!vision_enabled() || !pool_) {
                send_json(fd, 400, R"({"error":{"message":"Vision input received but --mmproj is not loaded"}})");
                return;
            }
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                media_hash = hash_media_bytes(raw_images);
                encoded_images.reserve(raw_images.size());
                try {
                    for (size_t k = 0; k < raw_images.size(); ++k) {
                        auto enc = q4_vision_->encode_bytes(raw_images[k].data(), raw_images[k].size(), *pool_);
                        std::printf("[qwen4-vision] HTTP image %zu/%zu: %dx%d -> %dx%d (grid %dx%d = %d tok) in %.1f ms\n",
                                    k + 1, raw_images.size(), enc.orig_w, enc.orig_h, enc.resized_w, enc.resized_h,
                                    enc.grid_h, enc.grid_w, enc.n_tokens(), enc.encode_ms);
                        std::fflush(stdout);
                        encoded_images.push_back(std::move(enc));
                    }
                } catch (const std::exception & e) {
                    std::ostringstream err;
                    err << R"({"error":{"message":")" << json_escape(e.what()) << R"("}})";
                    send_json(fd, 400, err.str());
                    return;
                }
                int32_t id_image_pad = tok_.find_token("<|image_pad|>");
                if (id_image_pad < 0) id_image_pad = engine_.config().ple_image_token_id;

                const std::string_view marker(kImgSlotMarker);
                size_t scan = 0;
                size_t img_idx = 0;
                while (scan < prompt.size()) {
                    const size_t pos_m = prompt.find(marker, scan);
                    const std::string seg = (pos_m == std::string::npos)
                        ? prompt.substr(scan)
                        : prompt.substr(scan, pos_m - scan);
                    if (!seg.empty()) {
                        auto seg_ids = tok_.encode(seg, true);
                        prompt_ids.insert(prompt_ids.end(), seg_ids.begin(), seg_ids.end());
                    }
                    if (pos_m == std::string::npos) break;
                    if (img_idx < encoded_images.size()) {
                        const auto & enc = encoded_images[img_idx];
                        if (first_image_pos == std::string::npos) first_image_pos = prompt_ids.size();
                        Qwen4ExpEngine::ImageSpan sp;
                        sp.start_idx = static_cast<int>(prompt_ids.size());
                        sp.grid_t = enc.grid_t;
                        sp.grid_h = enc.grid_h;
                        sp.grid_w = enc.grid_w;
                        sp.embd = enc.embeddings.data();
                        mm_spans.push_back(sp);
                        prompt_ids.insert(prompt_ids.end(), static_cast<size_t>(enc.n_tokens()), id_image_pad);
                        ++img_idx;
                    }
                    scan = pos_m + marker.size();
                }
            }
        } else {
            prompt_ids = tok_.encode(prompt, true);
        }
        if (tok_.add_bos_token() && (prompt_ids.empty() || prompt_ids[0] != tok_.bos_id())) {
            prompt_ids.insert(prompt_ids.begin(), tok_.bos_id());
            for (auto & sp : mm_spans) sp.start_idx += 1;
            if (first_image_pos != std::string::npos) first_image_pos += 1;
        }
        if (prompt_ids.empty()) {
            send_json(fd, 400, R"({"error":{"message":"Empty prompt"}})");
            return;
        }
        if (static_cast<int>(prompt_ids.size()) >= max_ctx_ - 4) {
            send_json(fd, 400, R"({"error":{"message":"Prompt exceeds context size"}})");
            return;
        }

        // Send SSE headers immediately if streaming
        if (stream) {
            const std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Accel-Buffering: no\r\n"
                "Connection: close\r\n\r\n";
            if (!send_str(fd, hdr)) return;
        }

        const size_t cache_n = prepare_prompt_kv_cache(prompt_ids, /*allow_cache=*/true, media_hash, first_image_pos);

        using Clock = std::chrono::steady_clock;
        auto tp0 = Clock::now();
        const size_t total_prompt = prompt_ids.size();
        // v1.3: Identify exact special-token prefix boundaries for Qwen4 Recurrent Checkpointing:
        //  - asst_ckpt_pos: right after the final `<|im_start|>` (before `assistant\n<think>...`), immune to BPE merges!
        //  - sys_ckpt_pos:  right after the first `<|im_end|>` when messages[0] is a long (>=64 tok) system prompt on >=8 GB RAM.
        size_t sys_ckpt_pos = 0;
        size_t asst_ckpt_pos = 0;
        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
            const int32_t id_im_start_ck = tok_.find_token("<|im_start|>");
            const int32_t id_im_end_ck   = tok_.find_token("<|im_end|>");
            if (id_im_start_ck >= 0 && total_prompt >= 20) {
                const size_t scan_lo = (total_prompt > 12) ? (total_prompt - 12) : 0;
                for (size_t k = total_prompt; k > scan_lo; --k) {
                    if (prompt_ids[k - 1] == id_im_start_ck && k < total_prompt && k >= 16) {
                        asst_ckpt_pos = k;
                        break;
                    }
                }
            }
            if (id_im_end_ck >= 0 && asst_ckpt_pos > 96) {
                const int64_t mem_mib = read_linux_mem_total_mib();
                const bool allow_sys_slot = (mem_mib <= 0 || mem_mib >= 7500);
                bool has_sys_msg = false;
                if (const auto * msgs = req.get("messages"); msgs && msgs->type == Json::Array && !msgs->arr.empty()) {
                    const auto * r0 = msgs->arr[0].get("role");
                    has_sys_msg = (r0 && r0->as_str() == "system");
                }
                if (allow_sys_slot && has_sys_msg) {
                    for (size_t k = 0; k < asst_ckpt_pos; ++k) {
                        if (prompt_ids[k] == id_im_end_ck) {
                            const size_t sp_pos = k + 1;
                            if (sp_pos >= 64 && sp_pos + 4 < asst_ckpt_pos) {
                                sys_ckpt_pos = sp_pos;
                            }
                            break;
                        }
                    }
                }
            }
        }
        // Batched prefill: B=512 on Qwen4 & MiniCPM5 (engines auto-cap chunk on low-RAM phones) cuts
        // 160E/256E MoE weight sweeps by 4x–8x on long web/code prompts (75+ tok/s vs 18 tok/s at B=64!).
        constexpr size_t kPrefillChunk =
            (std::is_same_v<EngineT, Qwen4ExpEngine> || std::is_same_v<EngineT, MiniCpm5Engine>) ? 512 : 64;
        std::vector<float> prev_h;
        std::vector<float> prev_mtp_hc;
        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
            if (q4_mtp_ && q4_mtp_->loaded()) {
                if (cache_n == 0) {
                    q4_mtp_->reset();
                    q4_cur_mtp_hc_.clear();
                } else {
                    q4_mtp_->truncate_kv(std::max(0, static_cast<int>(cache_n) - 1));
                    prev_mtp_hc = q4_cur_mtp_hc_;
                }
                q4_mtp_->register_prompt_tokens(prompt_ids.data(), static_cast<int>(total_prompt));
            }
        }
        bool saved_q4_turn_disk = false;
        for (size_t i = cache_n; i < total_prompt; ) {
            if (stop_flag_.load(std::memory_order_acquire)) return;
            size_t next_stop = std::min(total_prompt, i + kPrefillChunk);
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                if (sys_ckpt_pos > i && sys_ckpt_pos < next_stop) next_stop = sys_ckpt_pos;
                if (asst_ckpt_pos > i && asst_ckpt_pos < next_stop) next_stop = asst_ckpt_pos;
                if (!mm_spans.empty()) {
                    // Never split an ImageSpan across two step_batch_mm calls (step_batch_impl chunks internally at 256!)
                    for (const auto & sp : mm_spans) {
                        const size_t s0 = static_cast<size_t>(sp.start_idx);
                        const size_t s1 = s0 + static_cast<size_t>(sp.n_tokens());
                        if (next_stop > s0 && next_stop < s1) {
                            if (s0 > i) next_stop = s0;
                            else        next_stop = s1;
                        }
                    }
                }
            }
            const size_t chunk = next_stop - i;
            const bool is_last_chunk = (i + chunk == total_prompt);
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                const bool want_mtp_hc = (q4_mtp_ && q4_mtp_->loaded());
                if (!mm_spans.empty()) {
                    std::vector<Qwen4ExpEngine::ImageSpan> chunk_spans;
                    for (const auto & sp : mm_spans) {
                        const size_t s0 = static_cast<size_t>(sp.start_idx);
                        const size_t s1 = s0 + static_cast<size_t>(sp.n_tokens());
                        if (s0 >= i && s1 <= next_stop) {
                            auto cpy = sp;
                            cpy.start_idx = static_cast<int>(s0 - i);
                            chunk_spans.push_back(cpy);
                        }
                    }
                    engine_.step_batch_mm(prompt_ids.data() + i, static_cast<int>(chunk), chunk_spans,
                                          is_last_chunk ? static_cast<int>(chunk - 1) : static_cast<int>(chunk),
                                          want_mtp_hc);
                } else {
                    engine_.step_batch(prompt_ids.data() + i, static_cast<int>(chunk),
                                       is_last_chunk ? static_cast<int>(chunk - 1) : static_cast<int>(chunk),
                                       want_mtp_hc);
                }
            } else {
                engine_.step_batch(prompt_ids.data() + i, static_cast<int>(chunk),
                                   is_last_chunk ? static_cast<int>(chunk - 1) : static_cast<int>(chunk));
            }
            // Populate EAGLE-3 draft KV cache with exact ground-truth (h[t-1], tok[t]) pairs!
            if (eagle_ && eagle_->loaded() && pool_) {
                const auto & ch = (chunk == 1) ? engine_.batch_hidden() : engine_.chunk_hidden();
                for (size_t j = 0; j < chunk; ++j) {
                    if (!prev_h.empty()) {
                        eagle_->feed_kv(prev_h.data(), prompt_ids[i + j], *pool_);
                    }
                    if (j < ch.size()) prev_h = ch[j];
                    else prev_h = engine_.last_hidden();
                }
            }
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                if (q4_df2_ && q4_df2_->loaded()) {
                    if (i == cache_n) {
                        if (cache_n == 0) q4_df2_->reset();
                        else q4_df2_->truncate(static_cast<int>(cache_n));
                    }
                    q4_df2_->update_context(engine_.batch_taps().data(), static_cast<int>(chunk), static_cast<int>(i));
                }
                if (q4_e3_ && q4_e3_->loaded()) {
                    if (i == cache_n && (cache_n == 0 || !q4_e3_->is_synced(static_cast<int>(cache_n)))) {
                        q4_e3_->reset();
                    }
                    q4_e3_->commit_accepted(engine_.batch_taps().data(), prompt_ids.data() + i, static_cast<int>(chunk));
                }
                if (q4_mtp_ && q4_mtp_->loaded() && engine_.batch_res_hc().size() >= chunk) {
                    std::vector<int32_t> mtp_toks;
                    std::vector<const float *> mtp_hs;
                    mtp_toks.reserve(chunk);
                    mtp_hs.reserve(chunk);
                    int sync_pos0 = -1;
                    if (i > 0 && !prev_mtp_hc.empty()) {
                        sync_pos0 = static_cast<int>(i) - 1;
                        mtp_toks.push_back(prompt_ids[i]);
                        mtp_hs.push_back(prev_mtp_hc.data());
                    }
                    for (size_t j = 0; j + 1 < chunk; ++j) {
                        if (sync_pos0 < 0) sync_pos0 = static_cast<int>(i + j);
                        mtp_toks.push_back(prompt_ids[i + j + 1]);
                        mtp_hs.push_back(engine_.batch_res_hc()[j].data());
                    }
                    if (!mtp_toks.empty() && sync_pos0 >= 0) {
                        q4_mtp_->step_batch_sync(mtp_toks.data(), mtp_hs.data(),
                                                 static_cast<int>(mtp_toks.size()), sync_pos0);
                    }
                    prev_mtp_hc = engine_.batch_res_hc()[chunk - 1];
                }
            } else if constexpr (std::is_same_v<EngineT, MiniCpm5Engine>) {
                if (cpm_dspark_ && cpm_dspark_->loaded()) {
                    if (i == cache_n) {
                        if (cache_n == 0) cpm_dspark_->reset();
                        else cpm_dspark_->truncate_kv(static_cast<int>(cache_n));
                    }
                    cpm_dspark_->inject(engine_.batch_taps().data(), static_cast<int>(chunk), static_cast<int>(i));
                }
                if (q4_e3_ && q4_e3_->loaded()) {
                    // On MiniCPM5 (K=16 MoE), EAGLE-3 dense FP16 attention becomes net-negative above 4K context:
                    // skip feeding >=4K prompts into EAGLE-3 (saves prefill time + avoids 10K dense draft overhead).
                    if (total_prompt >= 4096) {
                        if (i == cache_n) q4_e3_->reset();
                    } else {
                        if (i == cache_n && (cache_n == 0 || !q4_e3_->is_synced(static_cast<int>(cache_n)))) {
                            q4_e3_->reset();
                        }
                        q4_e3_->commit_accepted(engine_.batch_taps().data(), prompt_ids.data() + i, static_cast<int>(chunk));
                    }
                }
                if (q4_df2_ && q4_df2_->loaded()) {
                    if (i == cache_n) {
                        if (cache_n == 0) q4_df2_->reset();
                        else q4_df2_->truncate(static_cast<int>(cache_n));
                    }
                    q4_df2_->update_context(engine_.batch_taps().data(), static_cast<int>(chunk), static_cast<int>(i));
                }
            } else if constexpr (std::is_same_v<EngineT, NanbeigeEngine> || std::is_same_v<EngineT, Inkling2Engine>) {
                if (q4_df2_ && q4_df2_->loaded()) {
                    if (i == cache_n) {
                        if (cache_n == 0) q4_df2_->reset();
                        else q4_df2_->truncate(static_cast<int>(cache_n));
                    }
                    q4_df2_->update_context(engine_.batch_taps().data(), static_cast<int>(chunk), static_cast<int>(i));
                }
            }
            for (size_t j = 0; j < chunk; ++j) cached_ids_.push_back(prompt_ids[i + j]);
            i += chunk;
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                if (sys_ckpt_pos > 0 && i == sys_ckpt_pos) {
                    const uint64_t mh = (first_image_pos >= sys_ckpt_pos) ? 0ULL : media_hash;
                    engine_.save_prefix_checkpoint(q4_sys_ckpt_, cached_ids_, mh);
                    if (q4_e3_ && q4_e3_->loaded()) q4_e3_->save_checkpoint(q4_sys_e3_ckpt_);
                    else q4_sys_e3_ckpt_.clear();
                    q4_sys_mtp_hc_ = prev_mtp_hc;
                    // Persist system-prompt + tool-schema prefix (e.g. Pi / OpenCode) to disk KV
                    // so fresh coding sessions reload the entire system prefix in <0.5s!
                    if (!kv_cache_dir_.empty()) {
                        const size_t min_toks = kv_disk_min_tokens();
                        if (sys_ckpt_pos >= min_toks && sys_ckpt_pos > cache_n) {
                            const uint64_t prev_mh = cached_media_hash_;
                            const size_t prev_saved = last_disk_kv_saved_len_;
                            cached_media_hash_ = mh;
                            try_save_kv_disk("prefill-sys");
                            cached_media_hash_ = prev_mh;
                            if (prev_saved > last_disk_kv_saved_len_) {
                                last_disk_kv_saved_len_ = prev_saved;
                            }
                        }
                    }
                }
                if (asst_ckpt_pos > 0 && i == asst_ckpt_pos) {
                    const uint64_t mh = (first_image_pos >= asst_ckpt_pos) ? 0ULL : media_hash;
                    engine_.save_prefix_checkpoint(q4_prompt_ckpt_, cached_ids_, mh);
                    if (q4_e3_ && q4_e3_->loaded()) q4_e3_->save_checkpoint(q4_prompt_e3_ckpt_);
                    else q4_prompt_e3_ckpt_.clear();
                    q4_prompt_mtp_hc_ = prev_mtp_hc;
                    // Persistent disk KV on recurrent Qwen4 MUST be saved at `asst_ckpt_pos`
                    // (before `assistant\n<think>...</think>`) so multi-turn cold restarts
                    // match the exact prefix bit-for-bit!
                    if (!kv_cache_dir_.empty()) {
                        const size_t min_toks = kv_disk_min_tokens();
                        const bool grew_enough = (last_disk_kv_saved_len_ == 0)
                            ? (asst_ckpt_pos >= min_toks)
                            : (asst_ckpt_pos >= last_disk_kv_saved_len_ + min_toks);
                        if (grew_enough && asst_ckpt_pos > cache_n) {
                            const uint64_t prev_mh = cached_media_hash_;
                            cached_media_hash_ = mh;
                            const auto sres = try_save_kv_disk("prefill-turn");
                            cached_media_hash_ = prev_mh;
                            if (sres.ok) saved_q4_turn_disk = true;
                        }
                    }
                }
            }
            if (stream && return_progress) {
                std::ostringstream ev;
                ev << "data: {\"prompt_progress\":{\"processed\":" << i
                   << ",\"total\":" << total_prompt << "}}\n\n";
                if (!send_str(fd, ev.str())) return;
            }
        }
        cached_media_hash_ = media_hash;
        if (!kv_cache_dir_.empty() && cached_ids_.size() == total_prompt && !saved_q4_turn_disk) {
            if constexpr (!std::is_same_v<EngineT, Qwen4ExpEngine>) {
                const size_t min_toks = kv_disk_min_tokens();
                if ((total_prompt >= 4096 && total_prompt > cache_n) ||
                    (total_prompt >= min_toks && total_prompt - cache_n >= min_toks)) {
                    try_save_kv_disk("prefill");
                }
            } else if (asst_ckpt_pos == 0) {
                const size_t min_toks = kv_disk_min_tokens();
                if ((total_prompt >= 4096 && total_prompt > cache_n) ||
                    (total_prompt >= min_toks && total_prompt - cache_n >= min_toks)) {
                    try_save_kv_disk("prefill");
                }
            }
        }
        auto tp1 = Clock::now();
        const double prompt_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        const int32_t id_model    = tok_.find_token("<|message_model|>");
        const int32_t id_text     = tok_.find_token("<|content_text|>");
        const int32_t id_think    = tok_.find_token("<|content_thinking|>");
        const int32_t id_end_msg  = tok_.find_token("<|end_message|>");
        const int32_t id_im_end   = tok_.find_token("<|im_end|>");
        const int32_t id_q_think  = tok_.find_token("<think>");
        const int32_t id_q_ethink = tok_.find_token("</think>");
        const int32_t id_end_samp = tok_.eos_id();

        bool in_thinking = (!prefilled_text && id_q_think >= 0 && id_im_end >= 0 && id_model < 0);
        bool in_text = prefilled_text;
        std::vector<std::string> allowed_tool_names;
        if (const auto * tools = req.get("tools"); tools && tools->type == Json::Array) {
            for (const auto & t : tools->arr) {
                if (const auto * fn = t.get("function"); fn && fn->get("name")) {
                    allowed_tool_names.push_back(fn->get("name")->as_str());
                } else if (const auto * nm = t.get("name"); nm && nm->type == Json::String) {
                    allowed_tool_names.push_back(nm->str);
                }
            }
        }
        const bool has_tools = !allowed_tool_names.empty();
        bool suppressing_tool_stream = false;
        std::string tool_stream_buf;
        size_t streamed_content_bytes = 0;
        int suppressed_keepalive_cnt = 0;
        std::string full_content, full_reasoning;
        std::string pending_utf8;

        const bool sp_greedy = (sp.temperature <= 1e-5f);
        std::vector<int32_t> recent_toks;
        if (sp.has_penalties(sp_greedy)) {
            const size_t tail_keep = (sp.repeat_last_n < 0)
                ? prompt_ids.size()
                : std::min<size_t>(prompt_ids.size(), static_cast<size_t>(std::max(0, sp.repeat_last_n)));
            recent_toks.assign(prompt_ids.end() - static_cast<std::ptrdiff_t>(tail_keep), prompt_ids.end());
            recent_toks.reserve(recent_toks.size() + static_cast<size_t>(max_tokens));
        }
        const int gen_start_idx = static_cast<int>(recent_toks.size());
        auto sample_cur = [&]() {
            return sample_token(sp, logit_bias, recent_toks, gen_start_idx, req_rng);
        };
        auto sample_vec = [&](const std::vector<float> & lg) {
            return sample_from(lg, sp, logit_bias, recent_toks, gen_start_idx, req_rng);
        };

        int predicted_n = 0;
        int spec_drafted = 0;
        int spec_accepted = 0;
        int spec_rounds = 0;
        auto read_ru_majflt = []() -> long {
            struct rusage ru {};
            return (::getrusage(RUSAGE_SELF, &ru) == 0) ? ru.ru_majflt : 0L;
        };
        const long flt_dec0 = read_ru_majflt();
        struct ScopedExactGreedy {
            EngineT & eng;
            explicit ScopedExactGreedy(EngineT & e, bool g) : eng(e) {
                if constexpr (requires { eng.set_exact_spec_greedy(true); }) eng.set_exact_spec_greedy(g);
            }
            ~ScopedExactGreedy() {
                if constexpr (requires { eng.set_exact_spec_greedy(true); }) eng.set_exact_spec_greedy(true);
            }
        } exact_greedy_guard(engine_, sp_greedy && !sp.has_penalties(true) && logit_bias.empty());
        auto tg0 = Clock::now();
        int32_t next_id = sample_cur();
        std::vector<float> cur_hidden = engine_.last_hidden();
        std::vector<float> cur_res_hc;
        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
            cur_res_hc = engine_.last_res_hc();
        }

        // Helper to process & emit one accepted token; returns false if generation should stop or client disconnected.
        bool client_ok = true;
        const int64_t pl_hits0 = prompt_lookup_.hits();
        const int64_t pl_prop0 = prompt_lookup_.proposed();
        const int64_t pl_acc0  = prompt_lookup_.accepted();
        auto is_pl_structured = [&](int32_t tok_id) -> bool {
            if (prompt_lookup_is_structured_piece(tok_.decode_piece(tok_id))) return true;
            if (!cached_ids_.empty() &&
                prompt_lookup_is_structured_piece(tok_.decode_piece(cached_ids_.back()))) {
                return true;
            }
            return false;
        };
        auto emit_accepted = [&](int32_t tok_id, bool & stop_now) -> bool {
            ++predicted_n;
            if (sp.has_penalties(sp_greedy)) recent_toks.push_back(tok_id);
            if (tok_id == id_end_samp || (id_im_end >= 0 && tok_id == id_im_end)) { stop_now = true; return false; }
            bool emit = false;
            stop_now = false;
            if (tok_id == id_model) {
                // channel header start
            } else if ((id_think >= 0 && tok_id == id_think) || (id_q_think >= 0 && tok_id == id_q_think)) {
                in_thinking = true;
                in_text = false;
                pending_utf8.clear();
            } else if ((id_text >= 0 && tok_id == id_text) || (id_q_ethink >= 0 && tok_id == id_q_ethink)) {
                in_thinking = false;
                in_text = true;
                pending_utf8.clear();
            } else if (id_end_msg >= 0 && tok_id == id_end_msg) {
                if (in_text) stop_now = true;
                else in_thinking = false;
            } else {
                if (!in_thinking && !in_text) in_text = true;
                emit = true;
            }
            if (emit) {
                pending_utf8 += tok_.decode_piece(tok_id);
                std::string piece = extract_valid_utf8(pending_utf8);
                if (!piece.empty()) {
                    if (in_thinking) full_reasoning += piece;
                    else full_content += piece;
                    if (stream) {
                        std::string to_send;
                        if (in_thinking || !has_tools) {
                            to_send = piece;
                        } else if (!suppressing_tool_stream) {
                            tool_stream_buf += piece;
                            const size_t p1 = tool_stream_buf.find("<tool_call");
                            const size_t p2 = tool_stream_buf.find("<function");
                            const size_t tc_pos = std::min(p1, p2);
                            if (tc_pos != std::string::npos) {
                                to_send = tool_stream_buf.substr(0, tc_pos);
                                tool_stream_buf.clear();
                                suppressing_tool_stream = true;
                            } else if (tool_stream_buf.size() > 11) {
                                // Keep trailing 11 chars in case "<tool_call>" spans across token boundaries
                                const size_t flush_n = tool_stream_buf.size() - 11;
                                to_send = tool_stream_buf.substr(0, flush_n);
                                tool_stream_buf.erase(0, flush_n);
                            }
                        } else {
                            // Keep HTTP SSE socket alive while buffering large multi-KB write tool calls
                            if (++suppressed_keepalive_cnt >= 16) {
                                suppressed_keepalive_cnt = 0;
                                if (!send_str(fd, ": keep-alive\n\n")) { client_ok = false; return false; }
                            }
                        }
                        if (!to_send.empty()) {
                            if (!in_thinking) streamed_content_bytes += to_send.size();
                            std::ostringstream ev;
                            ev << "data: {\"id\":\"chatcmpl-qc\",\"object\":\"chat.completion.chunk\",\"model\":\""
                               << json_escape(alias_) << "\",\"choices\":[{\"index\":0,\"delta\":{\""
                               << (in_thinking ? "reasoning_content" : "content") << "\":\""
                               << json_escape(to_send) << "\"},\"finish_reason\":null}]}\n\n";
                            if (!send_str(fd, ev.str())) { client_ok = false; return false; }
                        }
                    }
                }
            }
            return !stop_now;
        };

        // Lossless speculative decoding loop (Native Qwen4 MTP if loaded, EAGLE-3 for Inkling2, else zero-RAM Prompt Lookup!)
        struct ActivePoolGuard {
            ThreadPool * p;
            explicit ActivePoolGuard(ThreadPool * tp) : p(tp) { if (p) p->begin_active(); }
            ~ActivePoolGuard() { if (p) p->end_active(); }
        };
        ActivePoolGuard active_guard(pool_);
        PowerGovernor gov(cpu_duty_pct_, thermal_cap_c_, pool_);
        struct StepPaceGuard {
            PowerGovernor & g;
            const bool & ok;
            StepPaceGuard(PowerGovernor & gov_ref, const bool & client_ok_ref) : g(gov_ref), ok(client_ok_ref) {
                g.begin_step();
            }
            ~StepPaceGuard() {
                if (ok) g.end_step();
                else g.cancel_step();
            }
        };
        float nb_df2_ema_acc = static_cast<float>(std::max(1, spec_k_));
        float cpm_e3_acc_ema = 1.0f;
        int cpm_e3_rounds = 0;
        telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
        while (!stop_flag_.load(std::memory_order_acquire) && predicted_n < max_tokens && client_ok) {
            telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
            bool stop_now = false;
            if (!emit_accepted(next_id, stop_now)) {
                if (!client_ok) return;
                if (stop_now && next_id != id_end_samp && engine_.pos() < max_ctx_ - 2) {
                    const int s_pos = engine_.pos();
                    engine_.step(next_id, false);
                    if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                        if (q4_df2_ && q4_df2_->loaded()) q4_df2_->update_context(engine_.last_tap().data(), 1, s_pos);
                        if (q4_e3_ && q4_e3_->loaded())   q4_e3_->commit_accepted(engine_.last_tap().data(), &next_id, 1);
                    } else if constexpr (std::is_same_v<EngineT, MiniCpm5Engine>) {
                        if (cpm_dspark_ && cpm_dspark_->loaded()) cpm_dspark_->inject(engine_.last_tap().data(), 1, s_pos);
                        if (q4_e3_ && q4_e3_->loaded()) q4_e3_->commit_accepted(engine_.last_tap().data(), &next_id, 1);
                        if (q4_df2_ && q4_df2_->loaded()) q4_df2_->update_context(engine_.last_tap().data(), 1, s_pos);
                    } else if constexpr (std::is_same_v<EngineT, NanbeigeEngine> || std::is_same_v<EngineT, Inkling2Engine>) {
                        if (q4_df2_ && q4_df2_->loaded()) q4_df2_->update_context(engine_.last_tap().data(), 1, s_pos);
                    }
                    cached_ids_.push_back(next_id);
                }
                break;
            }
            if (predicted_n >= max_tokens || engine_.pos() >= max_ctx_ - 2) break;
            StepPaceGuard step_pace_guard(gov, client_ok);

            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                // Wave 9: Suffix-First (Wide-32, O(1)) -> DFlash2 (213 MiB parallel B=8!) -> MTP fallback!
                // Never falls through to Inkling2 path so DeltaNet/PLE state is ALWAYS exact.
                const int base_pos = engine_.pos();
                const int max_rem = std::min(max_tokens - predicted_n, max_ctx_ - 3 - base_pos);
                const bool has_e3  = (q4_e3_  && q4_e3_->loaded());
                const bool has_df2 = (q4_df2_ && q4_df2_->loaded());
                const bool has_mtp = (q4_mtp_ && q4_mtp_->loaded() && engine_.rope_pos() == engine_.pos());
                int32_t verify[65];
                verify[0] = next_id;
                int n_draft = 0;
                bool used_suffix = false;
                bool used_tree = false;
                bool mtp_pos_synced = false;
                SpecTree tree {};

                const bool has_neural = (has_e3 || has_df2 || has_mtp);
                const bool pl_on = prompt_lookup_enabled(has_neural, spec_k_, lookup_max_t_);
                if (pl_on && max_rem > 0) {
                    int vk_max_draft = PromptLookup::kDefaultMaxDraft;
                    if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                        if (engine_.vk_decode_active()) vk_max_draft = qc::Qwen4VkDecode::kMaxB - 1;
                    }
                    const int max_lookup = std::min({
                        vk_max_draft,
                        PromptLookup::kDefaultMaxDraft,
                        lookup_max_t_ > 0 ? lookup_max_t_ : PromptLookup::kDefaultMaxDraft,
                        max_rem});
                    int mlen = 0;
                    const int s_n = prompt_lookup_.propose(
                        cached_ids_, next_id, max_lookup, verify + 1, &mlen,
                        is_pl_structured(next_id), has_neural, 248000, id_end_samp, id_im_end);
                    if (s_n > 0) {
                        n_draft = s_n;
                        used_suffix = true;
                    }
                }
                if (n_draft == 0 && spec_k_ > 0 && max_rem > 0) {
                    if (n_draft == 0 && has_e3 && max_rem >= 1 && (base_pos + tree_max_nodes_ < max_ctx_ - 2)) {
                        const int max_d = std::min({spec_k_, max_rem, 5});
                        const int max_n = std::min({tree_max_nodes_, max_ctx_ - 3 - base_pos, SpecTree::kMaxNodes});
                        n_draft = q4_e3_->draft_tree(next_id, max_d, tree, max_n, tree_branch_thresh_, 0.10f);
                        used_tree = (n_draft > 0);
                    } else if (n_draft == 0 && has_df2 && spec_tree_ && max_rem >= 2 && (base_pos + tree_max_nodes_ < max_ctx_ - 2)) {
                        const int max_d = std::min({q4_df2_->max_drafts(), spec_k_, max_rem});
                        const int max_n = std::min({tree_max_nodes_, max_ctx_ - 3 - base_pos, SpecTree::kMaxNodes});
                        n_draft = q4_df2_->draft_tree(next_id, base_pos, max_d, tree, draft_conf_, tree_branch_thresh_, max_n);
                        used_tree = (n_draft > 0);
                    } else if (n_draft == 0 && has_df2) {
                        const int max_d = std::min({q4_df2_->max_drafts(), spec_k_, max_rem});
                        n_draft = q4_df2_->draft(next_id, base_pos, max_d, verify + 1, nullptr, draft_conf_);
                    } else if (n_draft == 0 && has_mtp && base_pos > 0) {
                        // S2-MoE (arXiv:2608.15018) + Lever Confidence-Gated Early Pruning: drop doomed low-conf
                        // or low-cumulative-prefix drafts BEFORE verify so MoE expert union never explodes!
                        const int max_d = std::min({64, spec_k_, max_rem});
                        const float * h_in = cur_res_hc.data();
                        int32_t tok_in = next_id;
                        float prefix_p = 1.0f;
                        for (int k = 0; k < max_d; ++k) {
                            float conf = 1.0f;
                            int32_t d = q4_mtp_->step(tok_in, h_in, base_pos - 1 + k, true, &conf);
                            if (k == 0) mtp_pos_synced = true;
                            prefix_p *= conf;
                            if (k == 0 && conf < spec_min_p_ * 0.40f) break;
                            if (k >= 1 && (conf < spec_min_p_ || prefix_p < spec_min_p_ * 0.55f)) break;
                            verify[1 + n_draft] = d;
                            ++n_draft;
                            tok_in = d;
                            h_in = q4_mtp_->last_res_hc().data();
                        }
                    }
                }

                if (n_draft <= 0) {
                    if (has_mtp && base_pos > 0) {
                        if (mtp_pos_synced) {
                            q4_mtp_->truncate_kv(base_pos);
                        } else {
                            q4_mtp_->truncate_kv(base_pos - 1);
                            q4_mtp_->step(next_id, cur_res_hc.data(), base_pos - 1, false);
                        }
                    }
                    engine_.step(next_id, true);
                    if (has_df2) q4_df2_->update_context(engine_.last_tap().data(), 1, base_pos);
                    if (has_e3)  q4_e3_->commit_accepted(engine_.last_tap().data(), &next_id, 1);
                    cached_ids_.push_back(next_id);
                    prompt_lookup_.note_neural_round();
                    cur_res_hc = engine_.last_res_hc();
                    next_id = sample_cur();
                    continue;
                }

                if (used_tree) {
                    const int B = tree.n_nodes;
                    engine_.begin_spec_verify_tree(B, tree.parents);
                    engine_.step_batch(tree.tokens, B, 0);
                    cached_ids_.push_back(next_id);
                    spec_drafted += n_draft; ++spec_rounds;

                    int acc_nodes[SpecTree::kMaxNodes];
                    int n_acc_path = 0;
                    acc_nodes[n_acc_path++] = 0;
                    int cur = 0;
                    int32_t bonus = -1;
                    bool ended = false;
                    while (true) {
                        const int32_t target_tok = sample_vec(engine_.batch_logits()[cur]);
                        int matched_child = -1;
                        for (int ch = cur + 1; ch < B; ++ch) {
                            if (tree.parents[ch] == cur && tree.tokens[ch] == target_tok) {
                                matched_child = ch;
                                break;
                            }
                        }
                        if (matched_child >= 0) {
                            acc_nodes[n_acc_path++] = matched_child;
                            ++spec_accepted;
                            bool d_stop = false;
                            if (!emit_accepted(target_tok, d_stop)) {
                                engine_.commit_spec_verify_path(acc_nodes, n_acc_path);
                                if (has_df2 || has_e3) {
                                    const size_t tdim = static_cast<size_t>(engine_.df2_n_taps()) * engine_.config().n_embd;
                                    std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                                    int32_t gtoks[SpecTree::kMaxNodes];
                                    for (int k = 0; k < n_acc_path; ++k) {
                                        gtoks[k] = tree.tokens[acc_nodes[k]];
                                        std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                                    engine_.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                                    tdim * sizeof(float));
                                    }
                                    if (has_df2) q4_df2_->update_context(gtaps.data(), n_acc_path, base_pos);
                                    if (has_e3)  q4_e3_->commit_accepted(gtaps.data(), gtoks, n_acc_path);
                                }
                                cached_ids_.push_back(target_tok);
                                if (!client_ok) return;
                                ended = true;
                                break;
                            }
                            cached_ids_.push_back(target_tok);
                            cur = matched_child;
                            if (predicted_n >= max_tokens || base_pos + n_acc_path >= max_ctx_ - 2) {
                                engine_.commit_spec_verify_path(acc_nodes, n_acc_path);
                                if (has_df2 || has_e3) {
                                    const size_t tdim = static_cast<size_t>(engine_.df2_n_taps()) * engine_.config().n_embd;
                                    std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                                    int32_t gtoks[SpecTree::kMaxNodes];
                                    for (int k = 0; k < n_acc_path; ++k) {
                                        gtoks[k] = tree.tokens[acc_nodes[k]];
                                        std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                                    engine_.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                                    tdim * sizeof(float));
                                    }
                                    if (has_df2) q4_df2_->update_context(gtaps.data(), n_acc_path, base_pos);
                                    if (has_e3)  q4_e3_->commit_accepted(gtaps.data(), gtoks, n_acc_path);
                                }
                                ended = true;
                                break;
                            }
                        } else {
                            bonus = target_tok;
                            break;
                        }
                    }
                    if (ended) break;
                    engine_.commit_spec_verify_path(acc_nodes, n_acc_path);
                    if (has_df2 || has_e3) {
                        const size_t tdim = static_cast<size_t>(engine_.df2_n_taps()) * engine_.config().n_embd;
                        std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                        int32_t gtoks[SpecTree::kMaxNodes];
                        for (int k = 0; k < n_acc_path; ++k) {
                            gtoks[k] = tree.tokens[acc_nodes[k]];
                            std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                        engine_.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                        tdim * sizeof(float));
                        }
                        if (has_df2) q4_df2_->update_context(gtaps.data(), n_acc_path, base_pos);
                        if (has_e3)  q4_e3_->commit_accepted(gtaps.data(), gtoks, n_acc_path);
                    }
                    suffix_.note_accept(0);
                    prompt_lookup_.note_neural_round();
                    if (static_cast<size_t>(acc_nodes[n_acc_path - 1]) < engine_.batch_res_hc().size()) {
                        cur_res_hc = engine_.batch_res_hc()[acc_nodes[n_acc_path - 1]];
                    }
                    next_id = bonus;
                    continue;
                }

                const int B = 1 + n_draft;
                engine_.begin_spec_verify(B);
                engine_.step_batch(verify, B, 0);
                cached_ids_.push_back(next_id);
                spec_drafted += n_draft; ++spec_rounds;

                int n_acc = 0;
                int32_t bonus = -1;
                bool ended = false;
                for (int j = 0; j < n_draft; ++j) {
                    int32_t target_tok = sample_vec(engine_.batch_logits()[j]);
                    if (target_tok == verify[1 + j]) {
                        ++n_acc;
                        ++spec_accepted;
                        bool d_stop = false;
                        if (!emit_accepted(verify[1 + j], d_stop)) {
                            engine_.commit_spec_verify(1 + n_acc);
                            if (has_df2) q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                            if (has_e3)  q4_e3_->commit_accepted(engine_.batch_taps().data(), verify, 1 + n_acc);
                            if (used_suffix) prompt_lookup_.note_result(n_draft, n_acc);
                            else prompt_lookup_.note_neural_round();
                            cached_ids_.push_back(verify[1 + j]);
                            if (!client_ok) return;
                            ended = true;
                            break;
                        }
                        cached_ids_.push_back(verify[1 + j]);
                        if (predicted_n >= max_tokens || engine_.pos() >= max_ctx_ - 2) {
                            engine_.commit_spec_verify(1 + n_acc);
                            if (has_df2) q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                            if (has_e3)  q4_e3_->commit_accepted(engine_.batch_taps().data(), verify, 1 + n_acc);
                            if (used_suffix) prompt_lookup_.note_result(n_draft, n_acc);
                            else prompt_lookup_.note_neural_round();
                            ended = true;
                            break;
                        }
                    } else {
                        bonus = target_tok;
                        break;
                    }
                }
                if (ended) break;
                engine_.commit_spec_verify(1 + n_acc);
                if (has_df2) q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                if (has_e3)  q4_e3_->commit_accepted(engine_.batch_taps().data(), verify, 1 + n_acc);
                if (used_suffix) prompt_lookup_.note_result(n_draft, n_acc);
                else prompt_lookup_.note_neural_round();
                if (has_mtp && base_pos > 0) {
                    if (used_suffix) {
                        q4_mtp_->truncate_kv(base_pos - 1);
                        int32_t sync_toks[65];
                        const float * sync_hs[65];
                        sync_toks[0] = verify[0];
                        sync_hs[0] = cur_res_hc.data();
                        for (int j = 0; j < n_acc; ++j) {
                            sync_toks[1 + j] = verify[1 + j];
                            sync_hs[1 + j] = engine_.batch_res_hc()[j].data();
                        }
                        q4_mtp_->step_batch_sync(sync_toks, sync_hs, 1 + n_acc, base_pos - 1);
                    } else {
                        q4_mtp_->truncate_kv(base_pos);
                        if (n_acc > 0) {
                            const float * sync_hs[65];
                            for (int j = 0; j < n_acc; ++j) sync_hs[j] = engine_.batch_res_hc()[j].data();
                            q4_mtp_->step_batch_sync(verify + 1, sync_hs, n_acc, base_pos);
                        }
                    }
                }
                if (static_cast<size_t>(n_acc) < engine_.batch_res_hc().size()) {
                    cur_res_hc = engine_.batch_res_hc()[n_acc];
                }
                next_id = (bonus >= 0) ? bonus : sample_vec(engine_.batch_logits()[n_draft]);
                continue;
            } else if constexpr (std::is_same_v<EngineT, MiniCpm5Engine>) {
                // MiniCPM5 Lossless Speculative Path: Suffix-First -> EAGLE-3 Tree (64 MiB!) -> DFLASH-2 -> Native DSpark!
                const int base_pos = engine_.pos();
                const int max_rem = std::min(max_tokens - predicted_n, max_ctx_ - 3 - base_pos);
                const bool has_e3 = (q4_e3_ && q4_e3_->loaded());
                const bool has_df2 = (q4_df2_ && q4_df2_->loaded());
                const bool has_dspark = (cpm_dspark_ && cpm_dspark_->loaded());
                int32_t verify[65];
                verify[0] = next_id;
                int n_draft = 0;
                bool used_suffix = false;
                bool used_tree = false;
                SpecTree tree {};

                // Adaptive EAGLE-3 guard for MiniCPM5 (K=16 MoE):
                // 1) Bypass above 4K context where EAGLE-3 dense FP16 attention + 5x BinKV union slow decode by 2-3x.
                // 2) Bypass after 6 warmup rounds if acceptance EMA < 45% (e.g. non-EN prose where B=5 expert fanout loses to B=1!).
                const bool cpm_e3_allow = has_e3 &&
                    (base_pos < 4096) &&
                    (base_pos + tree_max_nodes_ < max_ctx_ - 2) &&
                    q4_e3_->is_synced(base_pos) &&
                    (cpm_e3_rounds < 6 || cpm_e3_acc_ema >= 0.45f);
                // Decouple lossless PromptLookup from adaptive EAGLE-3 pause (keep active whenever lookup_max_t_ > 0)
                const bool has_neural = (has_e3 || has_df2 || has_dspark);
                const bool has_neural_active = (cpm_e3_allow || has_df2 || has_dspark);
                const bool pl_on = prompt_lookup_enabled(has_neural, spec_k_, lookup_max_t_,
                                                         /*allow_standalone_default=*/(lookup_max_t_ > 0));
                if (pl_on && max_rem > 0) {
                    int vk_max_draft = PromptLookup::kDefaultMaxDraft;
                    if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                        if (engine_.vk_decode_active()) vk_max_draft = qc::Qwen4VkDecode::kMaxB - 1;
                    }
                    const int max_lookup = std::min({
                        vk_max_draft,
                        PromptLookup::kDefaultMaxDraft,
                        lookup_max_t_ > 0 ? lookup_max_t_ : PromptLookup::kDefaultMaxDraft,
                        max_rem});
                    int mlen = 0;
                    const int s_n = prompt_lookup_.propose(
                        cached_ids_, next_id, max_lookup, verify + 1, &mlen,
                        is_pl_structured(next_id), has_neural_active, 130000, id_end_samp, id_im_end);
                    if (s_n > 0) {
                        n_draft = s_n;
                        used_suffix = true;
                    }
                }
                if (n_draft == 0 && spec_k_ > 0 && max_rem > 0) {
                    if (n_draft == 0 && cpm_e3_allow) {
                        const int max_d = std::min({spec_k_, max_rem, 5});
                        const int max_n = std::min({tree_max_nodes_, max_ctx_ - 3 - base_pos, SpecTree::kMaxNodes});
                        n_draft = q4_e3_->draft_tree(next_id, max_d, tree, max_n, tree_branch_thresh_, 0.12f);
                        used_tree = (n_draft > 0);
                    } else if (n_draft == 0 && has_df2) {
                        const int max_d = std::min({q4_df2_->max_drafts(), spec_k_, max_rem});
                        n_draft = q4_df2_->draft(next_id, base_pos, max_d, verify + 1, nullptr, draft_conf_);
                    } else if (n_draft == 0 && has_dspark) {
                        const int max_d = std::min({cpm_dspark_->block_size(), spec_k_, max_rem});
                        std::vector<int32_t> drafts;
                        cpm_dspark_->draft(next_id, base_pos, engine_, max_d, draft_conf_, drafts);
                        n_draft = static_cast<int>(drafts.size());
                        for (int k = 0; k < n_draft; ++k) verify[1 + k] = drafts[k];
                    }
                }

                if (n_draft <= 0) {
                    engine_.step(next_id, true);
                    if (has_dspark) cpm_dspark_->inject(engine_.last_tap().data(), 1, base_pos);
                    if (cpm_e3_allow) q4_e3_->commit_accepted(engine_.last_tap().data(), &next_id, 1);
                    if (has_df2)    q4_df2_->update_context(engine_.last_tap().data(), 1, base_pos);
                    cached_ids_.push_back(next_id);
                    prompt_lookup_.note_neural_round();
                    next_id = sample_cur();
                    continue;
                }

                if (used_tree) {
                    const int B = tree.n_nodes;
                    engine_.begin_spec_verify_tree(B, tree.parents);
                    engine_.step_batch(tree.tokens, B, 0);
                    cached_ids_.push_back(next_id);
                    spec_drafted += n_draft; ++spec_rounds;

                    int acc_nodes[SpecTree::kMaxNodes];
                    int n_acc_path = 0;
                    acc_nodes[n_acc_path++] = 0;
                    int cur = 0;
                    int32_t bonus = -1;
                    bool ended = false;
                    while (true) {
                        const int32_t target_tok = sample_vec(engine_.batch_logits()[cur]);
                        int matched_child = -1;
                        for (int ch = cur + 1; ch < B; ++ch) {
                            if (tree.parents[ch] == cur && tree.tokens[ch] == target_tok) {
                                matched_child = ch;
                                break;
                            }
                        }
                        if (matched_child >= 0) {
                            acc_nodes[n_acc_path++] = matched_child;
                            ++spec_accepted;
                            bool d_stop = false;
                            if (!emit_accepted(target_tok, d_stop)) {
                                engine_.commit_spec_verify_path(acc_nodes, n_acc_path);
                                const size_t tdim = static_cast<size_t>(engine_.df2_n_taps()) * engine_.config().n_embd;
                                std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                                int32_t gtoks[SpecTree::kMaxNodes];
                                for (int k = 0; k < n_acc_path; ++k) {
                                    gtoks[k] = tree.tokens[acc_nodes[k]];
                                    std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                                engine_.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                                tdim * sizeof(float));
                                }
                                q4_e3_->commit_accepted(gtaps.data(), gtoks, n_acc_path);
                                cached_ids_.push_back(target_tok);
                                if (!client_ok) return;
                                ended = true;
                                break;
                            }
                            cached_ids_.push_back(target_tok);
                            cur = matched_child;
                            if (predicted_n >= max_tokens || base_pos + n_acc_path >= max_ctx_ - 2) {
                                engine_.commit_spec_verify_path(acc_nodes, n_acc_path);
                                const size_t tdim = static_cast<size_t>(engine_.df2_n_taps()) * engine_.config().n_embd;
                                std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                                int32_t gtoks[SpecTree::kMaxNodes];
                                for (int k = 0; k < n_acc_path; ++k) {
                                    gtoks[k] = tree.tokens[acc_nodes[k]];
                                    std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                                engine_.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                                tdim * sizeof(float));
                                }
                                q4_e3_->commit_accepted(gtaps.data(), gtoks, n_acc_path);
                                ended = true;
                                break;
                            }
                        } else {
                            bonus = target_tok;
                            break;
                        }
                    }
                    if (ended) break;
                    engine_.commit_spec_verify_path(acc_nodes, n_acc_path);
                    const size_t tdim = static_cast<size_t>(engine_.df2_n_taps()) * engine_.config().n_embd;
                    std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                    int32_t gtoks[SpecTree::kMaxNodes];
                    for (int k = 0; k < n_acc_path; ++k) {
                        gtoks[k] = tree.tokens[acc_nodes[k]];
                        std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                    engine_.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                    tdim * sizeof(float));
                    }
                    q4_e3_->commit_accepted(gtaps.data(), gtoks, n_acc_path);
                    ++cpm_e3_rounds;
                    const float e3_r_acc = static_cast<float>(std::max(0, n_acc_path - 1)) /
                                           static_cast<float>(std::max(1, n_draft));
                    cpm_e3_acc_ema = (cpm_e3_rounds == 1)
                        ? e3_r_acc
                        : (0.75f * cpm_e3_acc_ema + 0.25f * e3_r_acc);
                    suffix_.note_accept(0);
                    prompt_lookup_.note_neural_round();
                    next_id = bonus;
                    continue;
                }

                const int B = 1 + n_draft;
                engine_.begin_spec_verify(B);
                // Adaptive B<=4 early-stop LM head verify (never touches 210 MB output.weight twice if reject in 0..3!)
                engine_.step_batch(verify, B, B);
                cached_ids_.push_back(next_id);
                spec_drafted += n_draft; ++spec_rounds;

                int n_acc = 0;
                int32_t bonus = -1;
                bool ended = false;
                static thread_local std::vector<float> srv_vlogits[4];
                for (int c0 = 0; c0 < B && bonus < 0 && !ended; c0 += 4) {
                    const int cn = std::min(4, B - c0);
                    const float * h_ptrs[4];
                    float * o_ptrs[4];
                    for (int j = 0; j < cn; ++j) {
                        srv_vlogits[j].resize(static_cast<size_t>(engine_.config().vocab_size));
                        h_ptrs[j] = engine_.batch_hidden()[c0 + j].data();
                        o_ptrs[j] = srv_vlogits[j].data();
                    }
                    engine_.compute_lm_head_batch_pub(h_ptrs, cn, o_ptrs);
                    for (int j = 0; j < cn; ++j) {
                        const int pos_j = c0 + j;
                        const int32_t target_tok = sample_vec(srv_vlogits[j]);
                        if (pos_j == n_draft) {
                            bonus = target_tok;
                            break;
                        }
                        if (target_tok == verify[1 + pos_j]) {
                            ++n_acc;
                            ++spec_accepted;
                            bool d_stop = false;
                            if (!emit_accepted(verify[1 + pos_j], d_stop)) {
                                engine_.commit_spec_verify(1 + n_acc);
                                if (has_dspark) {
                                    if (!used_suffix) cpm_dspark_->record_accepted(n_acc);
                                    cpm_dspark_->inject(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                                }
                                if (cpm_e3_allow) q4_e3_->commit_accepted(engine_.batch_taps().data(), verify, 1 + n_acc);
                                if (has_df2) q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                                if (used_suffix) prompt_lookup_.note_result(n_draft, n_acc);
                                else prompt_lookup_.note_neural_round();
                                cached_ids_.push_back(verify[1 + pos_j]);
                                if (!client_ok) return;
                                ended = true;
                                break;
                            }
                            cached_ids_.push_back(verify[1 + pos_j]);
                            if (predicted_n >= max_tokens || engine_.pos() >= max_ctx_ - 2) {
                                engine_.commit_spec_verify(1 + n_acc);
                                if (has_dspark) {
                                    if (!used_suffix) cpm_dspark_->record_accepted(n_acc);
                                    cpm_dspark_->inject(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                                }
                                if (cpm_e3_allow) q4_e3_->commit_accepted(engine_.batch_taps().data(), verify, 1 + n_acc);
                                if (has_df2) q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                                if (used_suffix) prompt_lookup_.note_result(n_draft, n_acc);
                                else prompt_lookup_.note_neural_round();
                                ended = true;
                                break;
                            }
                        } else {
                            bonus = target_tok;
                            break;
                        }
                    }
                }
                if (ended) break;
                engine_.commit_spec_verify(1 + n_acc);
                if (has_dspark) {
                    if (!used_suffix) cpm_dspark_->record_accepted(n_acc);
                    cpm_dspark_->inject(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                }
                if (cpm_e3_allow) q4_e3_->commit_accepted(engine_.batch_taps().data(), verify, 1 + n_acc);
                if (has_df2) q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                if (used_suffix) {
                    prompt_lookup_.note_result(n_draft, n_acc);
                } else {
                    prompt_lookup_.note_neural_round();
                }
                next_id = bonus;
                continue;
            } else if constexpr (std::is_same_v<EngineT, NanbeigeEngine>) {
                // Nanbeige4.3-3B Looped Lossless Speculative Path: Suffix-First -> Native DFlash2 (block-8, 0-ULP!)
                const int base_pos = engine_.pos();
                const int max_rem = std::min(max_tokens - predicted_n, max_ctx_ - 3 - base_pos);
                const bool has_df2 = (q4_df2_ && q4_df2_->loaded());
                int32_t verify[65];
                verify[0] = next_id;
                int n_draft = 0;
                bool used_suffix = false;

                if (spec_k_ > 0 && max_rem > 0) {
                    if (lookup_max_t_ > 0) {
                        const int max_lookup = std::min({24, lookup_max_t_, max_rem});
                        int mlen = 0;
                        const int min_suf = has_df2 ? 4 : 4;
                        const int s_n = suffix_.propose(cached_ids_, next_id, max_lookup, verify + 1, &mlen, min_suf);
                        if (s_n > 0 && (!has_df2 || (mlen >= 4 && s_n >= 4))) {
                            n_draft = s_n;
                            used_suffix = true;
                        }
                    }
                    if (n_draft == 0 && has_df2) {
                        const int eff_k = (draft_conf_ > 0.0f && spec_k_ > 2)
                            ? std::clamp(static_cast<int>(std::ceil(nb_df2_ema_acc)) + 1, 2, spec_k_)
                            : spec_k_;
                        const int max_d = std::min({q4_df2_->max_drafts(), eff_k, max_rem});
                        n_draft = q4_df2_->draft(next_id, base_pos, max_d, verify + 1, nullptr, draft_conf_);
                    }
                }

                if (n_draft <= 0) {
                    engine_.step(next_id, true);
                    if (has_df2) q4_df2_->update_context(engine_.last_tap().data(), 1, base_pos);
                    cached_ids_.push_back(next_id);
                    prompt_lookup_.note_neural_round();
                    next_id = sample_cur();
                    continue;
                }

                const int B = 1 + n_draft;
                engine_.step_batch(verify, B, 0);
                cached_ids_.push_back(next_id);
                spec_drafted += n_draft; ++spec_rounds;

                int n_acc = 0;
                int32_t bonus = -1;
                bool ended = false;
                for (int j = 0; j < n_draft; ++j) {
                    const int32_t target_tok = sample_vec(engine_.batch_logits()[j]);
                    if (target_tok == verify[1 + j]) {
                        ++n_acc;
                        ++spec_accepted;
                        bool d_stop = false;
                        if (!emit_accepted(verify[1 + j], d_stop)) {
                            engine_.restore_batch_step(n_acc);
                            if (has_df2) q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                            cached_ids_.push_back(verify[1 + j]);
                            if (!client_ok) return;
                            ended = true;
                            break;
                        }
                        cached_ids_.push_back(verify[1 + j]);
                        if (predicted_n >= max_tokens || engine_.pos() >= max_ctx_ - 2) {
                            engine_.restore_batch_step(n_acc);
                            if (has_df2) q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                            ended = true;
                            break;
                        }
                    } else {
                        bonus = target_tok;
                        break;
                    }
                }
                if (ended) break;
                engine_.restore_batch_step(n_acc);
                if (has_df2) {
                    q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                    if (!used_suffix) {
                        nb_df2_ema_acc = 0.70f * nb_df2_ema_acc + 0.30f * static_cast<float>(n_acc);
                        if (n_acc == n_draft && n_draft < spec_k_) {
                            nb_df2_ema_acc = std::max(nb_df2_ema_acc, static_cast<float>(n_draft) + 1.0f);
                        }
                    }
                }
                suffix_.note_accept(used_suffix ? n_acc : 0);
                next_id = (bonus >= 0) ? bonus : sample_vec(engine_.batch_logits()[n_draft]);
                continue;
            }

            // Inkling2 speculative path (Lookup-First -> DFLASH-2 -> 1-Pass LoRA Self-Spec -> EAGLE-3!)
            const int ink_base_pos = engine_.pos();
            if constexpr (std::is_same_v<EngineT, Inkling2Engine>) {
                // Keep 1-pass draft cache strictly synchronized as a prefix of cached_ids_ across turns!
                if (engine_.selfspec_loaded()) {
                    bool prefix_ok = (draft_cached_ids_.size() <= cached_ids_.size()) &&
                                     (static_cast<int>(draft_cached_ids_.size()) == engine_.draft_pos());
                    if (prefix_ok) {
                        for (size_t di = 0; di < draft_cached_ids_.size(); ++di) {
                            if (draft_cached_ids_[di] != cached_ids_[di]) { prefix_ok = false; break; }
                        }
                    }
                    if (!prefix_ok) {
                        engine_.reset_draft_state();
                        draft_cached_ids_.clear();
                    }
                }
            }
            int32_t draft[24];
            const int room_d = std::min(max_tokens - predicted_n, max_ctx_ - 3 - ink_base_pos);
            int n_draft = 0;
            bool eagle_step0_committed = false;
            bool used_selfspec = false;
            bool used_lookup = false;
            std::vector<int32_t> ss_pending;
            const bool ink_has_df2 = std::is_same_v<EngineT, Inkling2Engine> && (q4_df2_ && q4_df2_->loaded());
            if (room_d > 0 && (spec_k_ > 0 || lookup_max_t_ > 0)) {
                // 1) Free Prompt-Lookup first (exact n-gram copy from context, zero draft forward!)
                if (lookup_max_t_ > 0) {
                    const int max_l = std::min({23, lookup_max_t_, room_d});
                    if (max_l > 0) {
                        int mlen = 0;
                        const int s_n = suffix_.propose(cached_ids_, next_id, max_l, draft, &mlen, ink_has_df2 ? 4 : 3);
                        if (s_n > 0 && (!ink_has_df2 || (mlen >= 4 && s_n >= 4))) {
                            n_draft = s_n;
                            used_lookup = true;
                        }
                    }
                }
                // 2) Native DFLASH-2 block-diffusion drafter for Inkling2 (.tarkh)
                if constexpr (std::is_same_v<EngineT, Inkling2Engine>) {
                    if (n_draft <= 0 && spec_k_ > 0 && q4_df2_ && q4_df2_->loaded()) {
                        const int max_d = std::min({23, q4_df2_->max_drafts(), spec_k_, room_d});
                        if (max_d > 0) {
                            n_draft = q4_df2_->draft(next_id, ink_base_pos, max_d, draft, nullptr, draft_conf_);
                        }
                    }
                }
                // 3) 1-Pass LoRA Self-Speculative Drafting (tarat122/inkling-selfspec)
                if constexpr (std::is_same_v<EngineT, Inkling2Engine>) {
                    if (n_draft <= 0 && spec_k_ > 0 && engine_.selfspec_loaded()) {
                        const int max_ss = std::min({23, spec_k_, room_d});
                        if (max_ss > 0) {
                            ss_pending.assign(cached_ids_.begin() + static_cast<ptrdiff_t>(draft_cached_ids_.size()),
                                              cached_ids_.end());
                            ss_pending.push_back(next_id);
                            n_draft = engine_.propose_selfspec(ss_pending.data(), static_cast<int>(ss_pending.size()),
                                                               max_ss, selfspec_tau_, draft);
                            if (n_draft > 0) used_selfspec = true;
                        }
                    }
                }
                // 4) Legacy EAGLE-3 head fallback
                if (n_draft <= 0 && spec_k_ > 0 && eagle_ && eagle_->loaded() && pool_) {
                    const int max_e = std::min({6, spec_k_, room_d});
                    if (max_e > 0) {
                        n_draft = eagle_->propose(cur_hidden.data(), next_id, max_e, draft, *pool_, spec_min_p_);
                        eagle_step0_committed = true;
                    }
                }
            }

            if (n_draft <= 0) {
                if (spec_k_ > 0 && !eagle_step0_committed && eagle_ && eagle_->loaded() && pool_) {
                    eagle_->feed_kv(cur_hidden.data(), next_id, *pool_);
                }
                engine_.step(next_id, true);
                if constexpr (std::is_same_v<EngineT, Inkling2Engine>) {
                    if (q4_df2_ && q4_df2_->loaded()) {
                        q4_df2_->update_context(engine_.last_tap().data(), 1, ink_base_pos);
                    }
                }
                cached_ids_.push_back(next_id);
                cur_hidden = engine_.last_hidden();
                next_id = sample_cur();
                continue;
            }

            // Batched verification of [next_id, draft[0..n_draft-1]] in ONE pristine 3-pass forward!
            int32_t verify[25];
            verify[0] = next_id;
            for (int j = 0; j < n_draft; ++j) verify[j + 1] = draft[j];
            const int B = n_draft + 1;
            engine_.step_batch(verify, B, /*logits_from=*/0);
            if (!eagle_step0_committed && eagle_ && eagle_->loaded() && pool_) {
                eagle_->feed_kv(cur_hidden.data(), next_id, *pool_);
            }
            cached_ids_.push_back(next_id);
            spec_drafted += n_draft; ++spec_rounds;

            int32_t bonus = -1;
            bool ended = false;
            int n_acc = 0;
            for (int j = 0; j < n_draft; ++j) {
                int32_t target_tok = sample_vec(engine_.batch_logits()[j]);
                if (target_tok == draft[j]) {
                    ++spec_accepted;
                    ++n_acc;
                    if (eagle_ && eagle_->loaded() && pool_) {
                        eagle_->feed_kv(engine_.batch_hidden()[j].data(), draft[j], *pool_);
                    }
                    bool d_stop = false;
                    if (!emit_accepted(draft[j], d_stop)) {
                        if (!client_ok) return;
                        engine_.restore_batch_step(j + 1);
                        if constexpr (std::is_same_v<EngineT, Inkling2Engine>) {
                            if (q4_df2_ && q4_df2_->loaded()) {
                                q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, ink_base_pos);
                            }
                        }
                        cached_ids_.push_back(draft[j]);
                        ended = true;
                        break;
                    }
                    cached_ids_.push_back(draft[j]);
                    if (predicted_n >= max_tokens || engine_.pos() >= max_ctx_ - 2) {
                        engine_.restore_batch_step(j + 1);
                        if constexpr (std::is_same_v<EngineT, Inkling2Engine>) {
                            if (q4_df2_ && q4_df2_->loaded()) {
                                q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, ink_base_pos);
                            }
                        }
                        ended = true;
                        break;
                    }
                } else {
                    // Rollback exact shortconv + pos + SWA KV to after verify[j] (accepted tokens only!)
                    engine_.restore_batch_step(j);
                    cur_hidden = engine_.batch_hidden()[j];
                    bonus = target_tok;
                    break;
                }
            }
            if constexpr (std::is_same_v<EngineT, Inkling2Engine>) {
                if (!ended && q4_df2_ && q4_df2_->loaded()) {
                    q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, ink_base_pos);
                }
                if (used_selfspec) {
                    const int keep_d = std::min(n_acc, n_draft - 1);
                    engine_.rollback_draft(keep_d);
                    draft_cached_ids_.insert(draft_cached_ids_.end(), ss_pending.begin(), ss_pending.end());
                    for (int k = 0; k < keep_d; ++k) draft_cached_ids_.push_back(draft[k]);
                }
            }
            if (used_lookup) suffix_.note_accept(n_acc);
            if (ended) break;
            if (bonus >= 0) {
                next_id = bonus;
            } else {
                // ALL n_draft tokens accepted! Sample bonus token from position n_draft!
                cur_hidden = engine_.batch_hidden()[n_draft];
                next_id = sample_vec(engine_.batch_logits()[n_draft]);
            }
        }

        auto tg1 = Clock::now();
        if constexpr (!std::is_same_v<EngineT, Qwen4ExpEngine>) {
            if (!kv_cache_dir_.empty() && cached_ids_.size() >= kv_disk_min_tokens() &&
                (last_disk_kv_saved_len_ == 0 || cached_ids_.size() >= last_disk_kv_saved_len_ + 512)) {
                try_save_kv_disk("session");
            }
        }
        const double gen_s = std::max(1e-6, std::chrono::duration<double>(tg1 - tg0).count());
        const double decode_ms = gen_s * 1000.0;
        const double tps = predicted_n / gen_s;
        const long flt_dec_delta = std::max(0L, read_ru_majflt() - flt_dec0);
        const double spec_mean_len_turn = (spec_rounds > 0)
            ? (1.0 + static_cast<double>(spec_accepted) / static_cast<double>(spec_rounds))
            : 0.0;
        telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
        telemetry_spec_accepted_.fetch_add(spec_accepted, std::memory_order_relaxed);
        telemetry_spec_drafted_.fetch_add(spec_drafted, std::memory_order_relaxed);
        telemetry_spec_rounds_.fetch_add(spec_rounds, std::memory_order_relaxed);
        telemetry_last_majflt_decode_.store(flt_dec_delta, std::memory_order_relaxed);
        if (total_prompt > 0) {
            const double hit_pct = std::min(100.0, 100.0 * static_cast<double>(cache_n) / static_cast<double>(total_prompt));
            telemetry_last_prefix_hit_x10_.store(static_cast<int>(hit_pct * 10.0), std::memory_order_relaxed);
        }
        const int pp_eval_n_tel = (total_prompt > cache_n) ? static_cast<int>(total_prompt - cache_n) : 0;
        const double pp_tps_tel = (pp_eval_n_tel > 0 && prompt_ms > 0.0)
            ? (static_cast<double>(pp_eval_n_tel) * 1000.0 / prompt_ms) : 0.0;
        telemetry_last_pp_x100_.store(static_cast<int>(pp_tps_tel * 100.0), std::memory_order_relaxed);
        telemetry_last_tg_x100_.store(static_cast<int>(tps * 100.0), std::memory_order_relaxed);

        std::vector<ParsedToolCall> parsed_tools;
        std::string clean_content = full_content;
        if (has_tools) {
            parsed_tools = parse_tool_calls(full_content, clean_content, allowed_tool_names);
        }
        const std::string finish_reason = !parsed_tools.empty()
            ? "tool_calls"
            : (predicted_n >= max_tokens ? "length" : "stop");

        const double spec_pct = (spec_drafted > 0) ? (100.0 * spec_accepted / spec_drafted) : 0.0;
        std::fprintf(stderr, "[chat] prompt=%zu (cache=%zu) pp=%.0fms | gen=%d (%.2f tok/s) | spec=%d/%d (%.1f%%) | tools=%zu | finish=%s\n",
                     total_prompt, cache_n, prompt_ms, predicted_n, tps, spec_accepted, spec_drafted, spec_pct, parsed_tools.size(), finish_reason.c_str());
        const int64_t turn_pl_hits = prompt_lookup_.hits() - pl_hits0;
        const int64_t turn_pl_prop = prompt_lookup_.proposed() - pl_prop0;
        const int64_t turn_pl_acc  = prompt_lookup_.accepted() - pl_acc0;
        if (turn_pl_hits > 0) {
            const double pl_pct = (turn_pl_prop > 0) ? (100.0 * static_cast<double>(turn_pl_acc) / static_cast<double>(turn_pl_prop)) : 0.0;
            std::fprintf(stderr, "[prompt-lookup] hits=%lld proposed=%lld accepted=%lld (%.1f%%)\n",
                         static_cast<long long>(turn_pl_hits),
                         static_cast<long long>(turn_pl_prop),
                         static_cast<long long>(turn_pl_acc), pl_pct);
        }
        std::fflush(stderr);

        if (stream) {
            if (has_tools && !suppressing_tool_stream && !tool_stream_buf.empty()) {
                std::ostringstream ev;
                ev << "data: {\"id\":\"chatcmpl-qc\",\"object\":\"chat.completion.chunk\",\"model\":\""
                   << json_escape(alias_) << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                   << json_escape(tool_stream_buf) << "\"},\"finish_reason\":null}]}\n\n";
                send_str(fd, ev.str());
            } else if (has_tools && suppressing_tool_stream && parsed_tools.empty() && full_content.size() > streamed_content_bytes) {
                std::ostringstream ev;
                ev << "data: {\"id\":\"chatcmpl-qc\",\"object\":\"chat.completion.chunk\",\"model\":\""
                   << json_escape(alias_) << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                   << json_escape(full_content.substr(streamed_content_bytes)) << "\"},\"finish_reason\":null}]}\n\n";
                send_str(fd, ev.str());
            }
            for (size_t ti = 0; ti < parsed_tools.size(); ++ti) {
                std::ostringstream ev;
                ev << "data: {\"id\":\"chatcmpl-qc\",\"object\":\"chat.completion.chunk\",\"model\":\""
                   << json_escape(alias_) << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << ti
                   << ",\"id\":\"call_" << ti << "\",\"type\":\"function\",\"function\":{\"name\":\""
                   << json_escape(parsed_tools[ti].name) << "\",\"arguments\":\""
                   << json_escape(parsed_tools[ti].arguments_json) << "\"}}]},\"finish_reason\":null}]}\n\n";
                send_str(fd, ev.str());
            }
            const int prompt_eval_n = (total_prompt > cache_n) ? static_cast<int>(total_prompt - cache_n) : 0;
            const double prompt_tps = (prompt_eval_n > 0 && prompt_ms > 0.0)
                ? (static_cast<double>(prompt_eval_n) * 1000.0 / prompt_ms) : 0.0;
            std::ostringstream fin;
            fin << "data: {\"id\":\"chatcmpl-qc\",\"object\":\"chat.completion.chunk\",\"model\":\""
                << json_escape(alias_) << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}],"
                << "\"usage\":{\"prompt_tokens\":" << total_prompt << ",\"completion_tokens\":" << predicted_n
                << ",\"total_tokens\":" << (total_prompt + predicted_n) << "},"
                << "\"timings\":{\"prompt_n\":" << prompt_eval_n
                << ",\"prompt_ms\":" << prompt_ms
                << ",\"prompt_per_second\":" << prompt_tps
                << ",\"cache_n\":" << cache_n
                << ",\"predicted_n\":" << predicted_n
                << ",\"predicted_ms\":" << decode_ms
                << ",\"predicted_per_second\":" << tps
                << ",\"spec_drafted\":" << spec_drafted
                << ",\"spec_accepted\":" << spec_accepted
                << ",\"spec_mean_len\":" << spec_mean_len_turn << "}}\n\n"
                << "data: [DONE]\n\n";
            send_str(fd, fin.str());
        } else {
            const int prompt_eval_n = (total_prompt > cache_n) ? static_cast<int>(total_prompt - cache_n) : 0;
            const double prompt_tps = (prompt_eval_n > 0 && prompt_ms > 0.0)
                ? (static_cast<double>(prompt_eval_n) * 1000.0 / prompt_ms) : 0.0;
            std::ostringstream resp;
            resp << "{\"id\":\"chatcmpl-qc\",\"object\":\"chat.completion\",\"model\":\""
                 << json_escape(alias_) << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
            if (parsed_tools.empty() || !clean_content.empty()) {
                resp << "\"" << json_escape(clean_content) << "\"";
            } else {
                resp << "null";
            }
            if (!full_reasoning.empty()) {
                resp << ",\"reasoning_content\":\"" << json_escape(full_reasoning) << "\"";
            }
            if (!parsed_tools.empty()) {
                resp << ",\"tool_calls\":[";
                for (size_t ti = 0; ti < parsed_tools.size(); ++ti) {
                    if (ti) resp << ",";
                    resp << "{\"id\":\"call_" << ti << "\",\"type\":\"function\",\"function\":{\"name\":\""
                         << json_escape(parsed_tools[ti].name) << "\",\"arguments\":\""
                         << json_escape(parsed_tools[ti].arguments_json) << "\"}}";
                }
                resp << "]";
            }
            resp << "},\"finish_reason\":\"" << finish_reason << "\"}],"
                 << "\"usage\":{\"prompt_tokens\":" << total_prompt << ",\"completion_tokens\":" << predicted_n
                 << ",\"total_tokens\":" << (total_prompt + predicted_n) << "},"
                 << "\"timings\":{\"prompt_n\":" << prompt_eval_n
                 << ",\"prompt_ms\":" << prompt_ms
                 << ",\"prompt_per_second\":" << prompt_tps
                 << ",\"cache_n\":" << cache_n
                 << ",\"predicted_n\":" << predicted_n
                 << ",\"predicted_ms\":" << decode_ms
                 << ",\"predicted_per_second\":" << tps
                 << ",\"spec_drafted\":" << spec_drafted
                 << ",\"spec_accepted\":" << spec_accepted
                 << ",\"spec_mean_len\":" << spec_mean_len_turn << "}}";
            send_json(fd, 200, resp.str());
        }
    }

    double live_kv_ram_mb() const {
        if constexpr (requires { engine_.kv_ram_bytes(); }) {
            const size_t b = engine_.kv_ram_bytes();
            if (b > 0) return static_cast<double>(b) / (1024.0 * 1024.0);
        } else if constexpr (requires { engine_.kv_store().ram_bytes(); }) {
            const size_t b = engine_.kv_store().ram_bytes();
            if (b > 0) return static_cast<double>(b) / (1024.0 * 1024.0);
        }
        return kv_info_.kv_ram_mb;
    }

    double live_kv_spill_mb() const {
        if constexpr (requires { engine_.kv_spill_bytes(); }) {
            return static_cast<double>(engine_.kv_spill_bytes()) / (1024.0 * 1024.0);
        } else if constexpr (requires { engine_.kv_store().spill_bytes(); }) {
            return static_cast<double>(engine_.kv_store().spill_bytes()) / (1024.0 * 1024.0);
        }
        return 0.0;
    }

    bool live_mflash_enabled() const {
        if constexpr (requires { engine_.mflash_kv_enabled(); }) {
            return engine_.mflash_kv_enabled();
        }
        return false;
    }

    double live_mflash_hit_pct() const {
        if constexpr (requires { engine_.mflash_kv_enabled(); engine_.mflash_kv_store().stats(); }) {
            if (engine_.mflash_kv_enabled()) {
                const auto st = engine_.mflash_kv_store().stats();
                const uint64_t tot = st.hits + st.misses;
                if (tot > 0) return 100.0 * static_cast<double>(st.hits) / static_cast<double>(tot);
            }
        }
        return -1.0;
    }

    double live_expert_pool_mib() const {
        if constexpr (requires { engine_.quanta_pool_active(); engine_.quanta_pool().pool_bytes(); }) {
            if (engine_.quanta_pool_active()) {
                return static_cast<double>(engine_.quanta_pool().pool_bytes()) / (1024.0 * 1024.0);
            }
        }
        return -1.0;
    }

    std::string build_telemetry_json(bool full) const {
        const double temp_c = read_cpu_temp_c();
        const double power_w = read_live_power_w(/*allow_short_wait=*/false);
        const double rss_mib = read_process_rss_mib();
        const int threads = pool_ ? pool_->n_threads() : 1;
        const int kv_used = telemetry_kv_used_.load(std::memory_order_relaxed);
        const int64_t sa = telemetry_spec_accepted_.load(std::memory_order_relaxed);
        const int64_t sd = telemetry_spec_drafted_.load(std::memory_order_relaxed);
        const int64_t sr = telemetry_spec_rounds_.load(std::memory_order_relaxed);
        const double spec_acc = (sd > 0) ? (100.0 * static_cast<double>(sa) / static_cast<double>(sd)) : 0.0;
        const double spec_mean_len = (sr > 0) ? (1.0 + static_cast<double>(sa) / static_cast<double>(sr)) : -1.0;
        const int max_safe_ctx = kv_info_.max_safe_ram_ctx > 0 ? kv_info_.max_safe_ram_ctx : max_ctx_;
        const int kv_hot = kv_info_.kv_hot_tokens > 0 ? kv_info_.kv_hot_tokens : max_ctx_;
        const double kv_ram_mb = live_kv_ram_mb();
        const double kv_spill_mb = live_kv_spill_mb();
        const bool mflash_on = live_mflash_enabled();
        const double mflash_hit = live_mflash_hit_pct();
        const double exp_pool_mib = live_expert_pool_mib();
        const int64_t majflt_dec = telemetry_last_majflt_decode_.load(std::memory_order_relaxed);
        const int prefix_hit_x10 = telemetry_last_prefix_hit_x10_.load(std::memory_order_relaxed);
        const bool throttled = read_thermal_throttled(temp_c);
        const char * spec_mode_str = active_spec_mode();
        const bool spec_auto_on = spec_auto_ && (std::strcmp(spec_mode_str, "none") != 0);

        char buf[1536];
        if (!full) {
            std::snprintf(
                buf, sizeof(buf),
                "{\"status\":\"ok\",\"engine_version\":\"2.1.3\",\"temp_c\":%.2f,\"thermal_throttled\":%s,\"power_w\":%.2f,\"rss_mib\":%.1f,"
                "\"isa\":\"%s\",\"threads\":%d,\"cpu_duty_pct\":%d,"
                "\"kv_used\":%d,\"kv_max\":%d,\"max_ctx\":%d,\"max_safe_ram_ctx\":%d,"
                "\"kv_ram_mb\":%.1f,\"kv_ram_mib\":%.1f,\"kv_spill_mb\":%.1f,\"kv_spill_mib\":%.1f,"
                "\"kv_spill_enabled\":%s,\"mflash_enabled\":%s,\"spec_mode\":\"%s\",\"spec_auto\":%s,\"spec_acc\":%.1f}",
                temp_c, throttled ? "true" : "false", power_w, rss_mib, active_isa(), threads, cpu_duty_pct_,
                kv_used, max_ctx_, max_ctx_, max_safe_ctx,
                kv_ram_mb, kv_ram_mb, kv_spill_mb, kv_spill_mb,
                kv_info_.kv_spill_enabled ? "true" : "false", mflash_on ? "true" : "false",
                spec_mode_str, spec_auto_on ? "true" : "false", spec_acc
            );
            return std::string(buf);
        }

        uint64_t mem_tot = 0, mem_avail = 0, swap_tot = 0, swap_used = 0;
        double rss_tmp = 0.0;
        read_memory_telemetry(mem_tot, mem_avail, swap_tot, swap_used, rss_tmp);
        const BatteryTelemetry batt = read_battery_telemetry();
        const double last_pp = telemetry_last_pp_x100_.load(std::memory_order_relaxed) / 100.0;
        const double last_tg = telemetry_last_tg_x100_.load(std::memory_order_relaxed) / 100.0;

        std::ostringstream oss;
        oss << "{\"status\":\"ok\""
            << ",\"engine_version\":\"2.1.3\""
            << ",\"soc_name\":\"" << json_escape(soc_name_) << "\"";
        if (!device_model_.empty()) {
            oss << ",\"device_model\":\"" << json_escape(device_model_) << "\"";
        } else {
            oss << ",\"device_model\":null";
        }
        oss << ",\"os_version\":\"" << json_escape(os_version_) << "\"";
        if (!gpu_name_.empty()) {
            oss << ",\"gpu_name\":\"" << json_escape(gpu_name_) << "\"";
        } else {
            oss << ",\"gpu_name\":null";
        }
        oss << ",\"isa\":\"" << active_isa() << "\""
            << ",\"threads\":" << threads
            << ",\"cpu_duty_pct\":" << cpu_duty_pct_
            << ",\"thermal_cap_c\":" << thermal_cap_c_
            << ",\"power_mode\":\"" << json_escape(power_mode_) << "\""
            << ",\"temp_c\":" << temp_c
            << ",\"thermal_throttled\":" << (throttled ? "true" : "false")
            << ",\"power_w\":" << power_w
            << ",\"rss_mib\":" << rss_mib
            << ",\"mem_total_mib\":" << mem_tot
            << ",\"mem_avail_mib\":" << mem_avail
            << ",\"swap_used_mib\":" << swap_used
            << ",\"kv_used\":" << kv_used
            << ",\"kv_max\":" << max_ctx_
            << ",\"max_ctx\":" << max_ctx_
            << ",\"max_safe_ram_ctx\":" << max_safe_ctx
            << ",\"kv_bytes_per_tok\":" << kv_info_.kv_bytes_per_tok
            << ",\"kv_ram_mb\":" << kv_ram_mb
            << ",\"kv_ram_mib\":" << kv_ram_mb
            << ",\"kv_spill_mb\":" << kv_spill_mb
            << ",\"kv_spill_mib\":" << kv_spill_mb
            << ",\"kv_spill_enabled\":" << (kv_info_.kv_spill_enabled ? "true" : "false")
            << ",\"kv_spill_dir\":\"" << json_escape(kv_info_.kv_spill_dir) << "\""
            << ",\"kv_hot_tokens\":" << kv_hot
            << ",\"mflash_enabled\":" << (mflash_on ? "true" : "false");
        if (mflash_hit >= 0.0) oss << ",\"mflash_hit_pct\":" << mflash_hit;
        else oss << ",\"mflash_hit_pct\":null";
        if (exp_pool_mib >= 0.0) oss << ",\"expert_pool_mib\":" << exp_pool_mib;
        else oss << ",\"expert_pool_mib\":null";
        if (prefix_hit_x10 >= 0) oss << ",\"kv_prefix_cache_hit_pct\":" << (prefix_hit_x10 / 10.0);
        else oss << ",\"kv_prefix_cache_hit_pct\":null";
        oss << ",\"spec_mode\":\"" << spec_mode_str << "\""
            << ",\"spec_auto\":" << (spec_auto_on ? "true" : "false")
            << ",\"spec_acc\":" << spec_acc
            << ",\"spec_accepted\":" << sa
            << ",\"spec_drafted\":" << sd;
        if (spec_mean_len > 0.0) oss << ",\"spec_mean_len\":" << spec_mean_len;
        else oss << ",\"spec_mean_len\":null";
        oss << ",\"majflt_decode\":" << majflt_dec
            << ",\"last_pp_tps\":" << last_pp
            << ",\"last_tg_tps\":" << last_tg;
        if (batt.pct >= 0) oss << ",\"battery_pct\":" << batt.pct;
        else oss << ",\"battery_pct\":null";
        if (batt.is_charging >= 0) oss << ",\"is_charging\":" << (batt.is_charging ? "true" : "false");
        else oss << ",\"is_charging\":null";
        if (batt.temp_c >= 0.0) oss << ",\"battery_temp_c\":" << batt.temp_c;
        else oss << ",\"battery_temp_c\":null";
        if (batt.watts >= 0.0) oss << ",\"battery_watts\":" << batt.watts;
        else oss << ",\"battery_watts\":null";
        oss << "}";
        return oss.str();
    }

    void handle_client(int fd) {
        std::string method, target, body;
        std::map<std::string, std::string> headers;
        if (!read_http_request(fd, method, target, headers, body)) return;

        const std::string path = target.substr(0, target.find('?'));
        if (method == "OPTIONS") {
            send_cors_preflight(fd);
            return;
        }
        if (method == "GET" && path == "/health") {
            send_json(fd, 200, build_telemetry_json(/*full=*/false));
            return;
        }
        if (method == "GET" && path == "/tarkh/telemetry") {
            send_json(fd, 200, build_telemetry_json(/*full=*/true));
            return;
        }
        if (!authorized(headers)) {
            send_json(fd, 401, R"({"error":{"message":"Unauthorized"}})");
            return;
        }

        if (method == "GET" && (path == "/v1/models" || path == "/models")) {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(alias_)
                << "\",\"object\":\"model\",\"owned_by\":\"llamacpp\",\"max_ctx\":" << max_ctx_
                << ",\"supports_vision\":" << (vision_enabled() ? "true" : "false") << "}]}";
            send_json(fd, 200, oss.str());
            return;
        }
        if (method == "POST" && path == "/v1/kv/save") {
            std::lock_guard<std::mutex> lk(infer_mu_);
            if (kv_cache_dir_.empty()) {
                send_json(fd, 400, R"json({"error":{"message":"KV disk cache not enabled (pass --kv-cache-dir <dir>)"}})json");
                return;
            }
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine> || std::is_same_v<EngineT, MiniCpm5Engine>) {
                const auto res = try_save_kv_disk("api", /*force=*/true);
                std::ostringstream oss;
                oss << "{\"saved\":" << (res.ok ? "true" : "false")
                    << ",\"n_tokens\":" << res.saved_tokens
                    << ",\"bytes\":" << res.file_bytes
                    << ",\"elapsed_ms\":" << res.elapsed_ms
                    << ",\"path\":\"" << json_escape(res.path) << "\"}";
                send_json(fd, 200, oss.str());
            } else {
                send_json(fd, 400, R"({"error":{"message":"Persistent disk KV cache is supported on Qwen4 and MiniCPM5"}})");
            }
            return;
        }
        if (method == "GET" && path == "/props") {
            std::ostringstream oss;
            oss << "{\"default_generation_settings\":{\"n_ctx\":" << max_ctx_ << "},"
                << "\"chat_template\":\"" << json_escape(tok_.chat_template()) << "\","
                << "\"chat_template_caps\":{\"supports_reasoning_effort\":true,"
                << "\"reasoning_effort_levels\":[\"none\",\"minimal\",\"low\",\"medium\",\"high\",\"xhigh\"]},"
                << "\"modalities\":{\"vision\":" << (vision_enabled() ? "true" : "false") << "}}";
            send_json(fd, 200, oss.str());
            return;
        }
        if (method == "POST" && path == "/tokenize") {
            Json req;
            JsonParser p(body);
            if (!p.parse(req)) { send_json(fd, 400, R"({"error":{"message":"Invalid JSON"}})"); return; }
            const std::string content = req.get("content") ? req.get("content")->as_str() : "";
            const bool parse_sp = req.get("parse_special") ? req.get("parse_special")->as_bool(true) : true;
            auto ids = tok_.encode(content, parse_sp);
            std::ostringstream oss;
            oss << "{\"tokens\":[";
            for (size_t i = 0; i < ids.size(); ++i) oss << (i ? "," : "") << ids[i];
            oss << "]}";
            send_json(fd, 200, oss.str());
            return;
        }
        if (method == "POST" && path.rfind("/slots/", 0) == 0) {
            std::lock_guard<std::mutex> lk(infer_mu_);
            if (target.find("action=erase") != std::string::npos) {
                engine_.reset_state();
                cached_ids_.clear();
                cached_media_hash_ = 0;
                clear_q4_checkpoints();
                suffix_.reset();
                prompt_lookup_.reset_index();
                telemetry_kv_used_.store(0, std::memory_order_relaxed);
                send_json(fd, 200, R"({"n_erased":1})");
            } else if (target.find("action=save") != std::string::npos) {
                Json req;
                JsonParser p(body);
                std::string fname = (p.parse(req) && req.get("filename")) ? req.get("filename")->as_str() : "";
                if (slot_save_path_.empty() || !is_safe_filename(fname)) {
                    send_json(fd, 200, R"({"n_saved":0})");
                } else {
                    const std::string full = slot_save_path_ + "/" + fname;
                    const bool ok = engine_.save_slot(full, cached_ids_);
                    std::ostringstream oss;
                    oss << "{\"n_saved\":" << (ok ? engine_.pos() : 0) << "}";
                    send_json(fd, 200, oss.str());
                }
            } else if (target.find("action=restore") != std::string::npos) {
                Json req;
                JsonParser p(body);
                std::string fname = (p.parse(req) && req.get("filename")) ? req.get("filename")->as_str() : "";
                if (slot_save_path_.empty() || !is_safe_filename(fname)) {
                    send_json(fd, 200, R"({"n_restored":0})");
                } else {
                    const std::string full = slot_save_path_ + "/" + fname;
                    const bool ok = engine_.restore_slot(full, cached_ids_);
                    if (ok) {
                        clear_q4_checkpoints();
                        suffix_.reset();
                        prompt_lookup_.reset_index();
                        telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
                    }
                    std::ostringstream oss;
                    oss << "{\"n_restored\":" << (ok ? engine_.pos() : 0) << "}";
                    send_json(fd, 200, oss.str());
                }
            } else {
                send_json(fd, 200, R"({})");
            }
            return;
        }
        if (method == "POST" && (path == "/completion" || path == "/v1/completions")) {
            std::lock_guard<std::mutex> lk(infer_mu_);
            if (stop_flag_.load(std::memory_order_acquire)) return;
            handle_completion(fd, body);
            return;
        }
        if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
            std::lock_guard<std::mutex> lk(infer_mu_);
            if (stop_flag_.load(std::memory_order_acquire)) return;
            handle_chat_completions(fd, body);
            return;
        }
        send_json(fd, 404, R"({"error":{"message":"Not found"}})");
    }
};

} // namespace qc
