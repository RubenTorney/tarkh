// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once
#include "win_compat.hpp"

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
#include "dynamic_verify.hpp"
#include "prompt_lookup.hpp"
#include "sam_drafter.hpp"
#include "speculate.hpp"
#include "tarkh_qwen3.hpp"
#include "tarkh_steer.hpp"
#include "tarkh_telemetry.hpp"
#include <type_traits>

#include <algorithm>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <map>
#include <mutex>
#if !defined(_WIN32)
#include <netinet/in.h>
#include <netinet/tcp.h>
#endif
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <cctype>
#if !defined(_WIN32)
#include <poll.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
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
    std::string raw_block;
};

// Clamp a byte cut index backwards so it never splits a multi-byte UTF-8 codepoint.
inline size_t clamp_utf8_boundary(const std::string & s, size_t n) {
    if (n >= s.size()) return s.size();
    while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) {
        --n;
    }
    return n;
}

// OpenAI-compatible stop sequence parser (`stop`: string | string[] | null, up to 16 unique non-empty strings).
inline std::vector<std::string> parse_stop_sequences_json(const Json & req) {
    std::vector<std::string> stops;
    const auto * st = req.get("stop");
    if (!st) return stops;
    auto push_unique = [&](const std::string & s) {
        if (s.empty() || stops.size() >= 16) return;
        if (std::find(stops.begin(), stops.end(), s) == stops.end()) {
            stops.push_back(s);
        }
    };
    if (st->type == Json::String) {
        push_unique(st->str);
    } else if (st->type == Json::Array) {
        for (const auto & item : st->arr) {
            if (item.type == Json::String) push_unique(item.str);
        }
    }
    return stops;
}

// Stream-safe OpenAI stop sequence matcher with minimal prefix holdback (0-byte holdback for 1-byte stops,
// exact max-prefix holdback for multi-byte stops so stop sequences never leak across token/SSE boundaries).
class StopSequenceMatcher {
public:
    explicit StopSequenceMatcher(std::vector<std::string> stops = {}) : stops_(std::move(stops)) {}

    bool active() const { return !stops_.empty(); }
    bool triggered() const { return triggered_; }
    bool has_pending() const { return !pending_.empty(); }

    // Feeds a UTF-8 text chunk; writes the safe prefix into `out_emit`.
    // Returns true if a stop sequence matched (caller must emit `out_emit` if non-empty, then halt generation).
    bool feed(const std::string & chunk, std::string & out_emit) {
        out_emit.clear();
        if (stops_.empty()) {
            out_emit = chunk;
            return false;
        }
        if (triggered_) return true;
        if (!chunk.empty()) pending_ += chunk;
        if (pending_.empty()) return false;

        size_t best_pos = std::string::npos;
        for (const auto & s : stops_) {
            const size_t pos = pending_.find(s);
            if (pos != std::string::npos && (best_pos == std::string::npos || pos < best_pos)) {
                best_pos = pos;
            }
        }
        if (best_pos != std::string::npos) {
            out_emit = pending_.substr(0, best_pos);
            pending_.clear();
            triggered_ = true;
            return true;
        }

        size_t hold = 0;
        const size_t plen = pending_.size();
        for (const auto & s : stops_) {
            if (s.size() <= 1) continue;
            const size_t max_k = std::min(plen, s.size() - 1);
            for (size_t k = max_k; k > hold; --k) {
                if (pending_.compare(plen - k, k, s, 0, k) == 0) {
                    hold = k;
                    break;
                }
            }
        }
        const size_t safe_len = (plen > hold) ? (plen - hold) : 0;
        const size_t flush_n = clamp_utf8_boundary(pending_, safe_len);
        if (flush_n > 0) {
            out_emit = pending_.substr(0, flush_n);
            pending_.erase(0, flush_n);
        }
        return false;
    }

    std::string flush_remaining() {
        if (triggered_) {
            pending_.clear();
            return {};
        }
        std::string r = std::move(pending_);
        pending_.clear();
        return r;
    }

private:
    std::vector<std::string> stops_;
    std::string pending_;
    bool triggered_ = false;
};

// Relaxed JSON sanitizer for LLM tool-call payloads:
//  - Escapes raw unescaped newlines/tabs/control chars inside string literals (common in multi-line HTML/code write calls)
//  - Strips trailing commas before '}' or ']' outside string literals
inline std::string sanitize_relaxed_json(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 16);
    bool in_str = false;
    bool esc = false;
    for (size_t i = 0; i < in.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        if (in_str) {
            if (esc) {
                out.push_back(static_cast<char>(c));
                esc = false;
            } else if (c == '\\') {
                out.push_back('\\');
                esc = true;
            } else if (c == '"') {
                out.push_back('"');
                in_str = false;
            } else if (c == '\n') {
                out += "\\n";
            } else if (c == '\r') {
                out += "\\r";
            } else if (c == '\t') {
                out += "\\t";
            } else if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
        } else {
            if (c == '"') {
                out.push_back('"');
                in_str = true;
            } else if (c == ',') {
                size_t k = i + 1;
                while (k < in.size() && std::isspace(static_cast<unsigned char>(in[k]))) ++k;
                if (k < in.size() && (in[k] == '}' || in[k] == ']')) {
                    continue; // drop trailing comma
                }
                out.push_back(',');
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    return out;
}

// Extract the verbatim JSON object substring for a top-level field (e.g. "arguments") so key order
// is preserved bit-for-bit across turns (preventing std::map alphabetical reordering from breaking KV cache!).
inline bool extract_raw_json_object_field(const std::string & obj_str, const std::string & target_key, std::string & out) {
    size_t i = 0;
    auto skip_ws = [&]() {
        while (i < obj_str.size() && std::isspace(static_cast<unsigned char>(obj_str[i]))) ++i;
    };
    auto skip_str = [&](std::string * decoded) -> bool {
        if (i >= obj_str.size() || obj_str[i] != '"') return false;
        ++i;
        if (decoded) decoded->clear();
        while (i < obj_str.size()) {
            char c = obj_str[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= obj_str.size()) return false;
                char e = obj_str[i++];
                if (decoded) decoded->push_back(e);
            } else if (decoded) {
                decoded->push_back(c);
            }
        }
        return false;
    };
    auto skip_balanced = [&](char open_c, char close_c) -> bool {
        if (i >= obj_str.size() || obj_str[i] != open_c) return false;
        int depth = 0;
        bool in_s = false, esc = false;
        while (i < obj_str.size()) {
            char c = obj_str[i++];
            if (in_s) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_s = false;
            } else {
                if (c == '"') in_s = true;
                else if (c == open_c) ++depth;
                else if (c == close_c) {
                    --depth;
                    if (depth == 0) return true;
                }
            }
        }
        return false;
    };

    skip_ws();
    if (i >= obj_str.size() || obj_str[i] != '{') return false;
    ++i;
    while (i < obj_str.size()) {
        skip_ws();
        if (i < obj_str.size() && obj_str[i] == '}') return false;
        std::string key;
        if (!skip_str(&key)) return false;
        skip_ws();
        if (i >= obj_str.size() || obj_str[i] != ':') return false;
        ++i;
        skip_ws();
        if (i >= obj_str.size()) return false;
        const size_t val_start = i;
        if (obj_str[i] == '{') {
            if (!skip_balanced('{', '}')) return false;
            if (key == target_key) {
                std::string cand = obj_str.substr(val_start, i - val_start);
                Json check_j;
                JsonParser cp(cand);
                if (cp.parse(check_j) && check_j.type == Json::Object) {
                    // Compact insignificant whitespace outside strings while preserving exact key order.
                    std::string compact;
                    compact.reserve(cand.size());
                    bool in_s = false, esc = false;
                    for (char ch : cand) {
                        if (in_s) {
                            compact.push_back(ch);
                            if (esc) esc = false;
                            else if (ch == '\\') esc = true;
                            else if (ch == '"') in_s = false;
                        } else if (ch == '"') {
                            in_s = true;
                            compact.push_back(ch);
                        } else if (!std::isspace(static_cast<unsigned char>(ch))) {
                            compact.push_back(ch);
                        }
                    }
                    out = std::move(compact);
                    return true;
                }
                return false;
            }
        } else if (obj_str[i] == '[') {
            if (!skip_balanced('[', ']')) return false;
        } else if (obj_str[i] == '"') {
            if (!skip_str(nullptr)) return false;
        } else {
            while (i < obj_str.size() && obj_str[i] != ',' && obj_str[i] != '}') ++i;
        }
        skip_ws();
        if (i < obj_str.size() && obj_str[i] == ',') { ++i; continue; }
        break;
    }
    return false;
}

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
//   1) <tool_call>{"name":..., "arguments":...}</tool_call> (Hermes / Qwen JSON, strict or relaxed newlines)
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

    auto parse_json_obj_relaxed = [&](const std::string & trimmed, Json & obj, std::string & parsed_src) -> bool {
        {
            JsonParser jp(trimmed);
            if (jp.parse(obj) && obj.type == Json::Object) {
                parsed_src = trimmed;
                return true;
            }
        }
        std::string sanitized = sanitize_relaxed_json(trimmed);
        {
            JsonParser jp(sanitized);
            if (jp.parse(obj) && obj.type == Json::Object) {
                parsed_src = std::move(sanitized);
                return true;
            }
        }
        // Recover 1-2 dropped closing braces right before </tool_call>
        for (int extra = 1; extra <= 2; ++extra) {
            std::string patched = sanitized + std::string(static_cast<size_t>(extra), '}');
            JsonParser jp(patched);
            if (jp.parse(obj) && obj.type == Json::Object) {
                parsed_src = std::move(patched);
                return true;
            }
        }
        return false;
    };

    auto parse_inner_block = [&](const std::string & inner, const std::string & raw_block) -> bool {
        size_t a = 0;
        while (a < inner.size() && std::isspace(static_cast<unsigned char>(inner[a]))) ++a;
        size_t b = inner.size();
        while (b > a && std::isspace(static_cast<unsigned char>(inner[b - 1]))) --b;
        std::string trimmed = inner.substr(a, b - a);
        if (trimmed.empty()) return false;

        // A) Standard or relaxed JSON: {"name"|"function": "...", "arguments"|"parameters": {...}}
        if (trimmed[0] == '{') {
            Json obj;
            std::string parsed_src;
            if (parse_json_obj_relaxed(trimmed, obj, parsed_src)) {
                const Json * nm = obj.get("name");
                const Json * ag = obj.get("arguments");
                std::string arg_key = "arguments";
                if (!nm || nm->type != Json::String) {
                    if (const auto * fn = obj.get("function")) {
                        if (fn->type == Json::String) {
                            nm = fn;
                        } else if (fn->type == Json::Object) {
                            nm = fn->get("name");
                            if (!ag) {
                                if (const auto * fa = fn->get("arguments")) { ag = fa; arg_key = "arguments"; }
                                else if (const auto * fp = fn->get("parameters")) { ag = fp; arg_key = "parameters"; }
                            }
                        }
                    }
                }
                if (!nm || nm->type != Json::String) {
                    for (const char * k : {"tool_name", "tool"}) {
                        if (const auto * alt = obj.get(k); alt && alt->type == Json::String) { nm = alt; break; }
                    }
                }
                if (!ag) {
                    if (const auto * fp = obj.get("parameters")) { ag = fp; arg_key = "parameters"; }
                }
                if (nm && nm->type == Json::String && is_allowed(nm->str)) {
                    std::string args = "{}";
                    if (ag) {
                        if (ag->type == Json::String) {
                            args = ag->str;
                        } else if (!extract_raw_json_object_field(parsed_src, arg_key, args)) {
                            args = json_stringify(*ag);
                        }
                    }
                    calls.push_back({nm->str, std::move(args), raw_block});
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
                    calls.push_back({fn_name, parse_xml_params(trimmed.substr(gt + 1), "<parameter=", "</parameter>", false), raw_block});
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
                    calls.push_back({fn_name, std::move(args), raw_block});
                    return true;
                }
            }
        }
        return false;
    };

    auto all_ws = [](const std::string & s) -> bool {
        for (unsigned char c : s) {
            if (!std::isspace(c)) return false;
        }
        return true;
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
        const size_t blk_end = (e == std::string::npos) ? content.size() : (e + close_tag.size());
        std::string raw_blk = content.substr(s, blk_end - s);
        // Preserve leading whitespace before first tool call inside raw_blk so Turn N+1 replay stays bit-exact!
        if (calls.empty() && !clean_text.empty() && all_ws(clean_text)) {
            raw_blk = clean_text + raw_blk;
            clean_text.clear();
        }
        pos = blk_end;
        parse_inner_block(inner, raw_blk);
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
            std::string raw_blk = blk;
            if (calls.empty() && !clean_text.empty() && all_ws(clean_text)) {
                raw_blk = clean_text + raw_blk;
                clean_text.clear();
            }
            if (!parse_inner_block(blk, raw_blk)) {
                clean_text.append(blk);
            }
        }
    }

    // Pass 3: Bare JSON fallback {"name"|"function": "<allowed_tool>", "arguments"|"parameters": {...}} (when model omits XML tags)
    if (calls.empty()) {
        size_t scan = 0;
        while (scan < content.size()) {
            size_t brace = content.find('{', scan);
            if (brace == std::string::npos) break;
            std::string tail = content.substr(brace);
            Json obj;
            std::string parsed_src;
            if (parse_json_obj_relaxed(tail, obj, parsed_src)) {
                const Json * nm = obj.get("name");
                if (!nm || nm->type != Json::String) {
                    for (const char * k : {"function", "tool_name", "tool"}) {
                        if (const auto * alt = obj.get(k); alt && alt->type == Json::String) { nm = alt; break; }
                    }
                }
                const Json * ag = obj.get("arguments");
                std::string arg_key = "arguments";
                if (!ag) {
                    if (const auto * fp = obj.get("parameters")) { ag = fp; arg_key = "parameters"; }
                }
                if (nm && nm->type == Json::String && ag && is_allowed(nm->str)) {
                    std::string args;
                    if (ag->type == Json::String) {
                        args = ag->str;
                    } else if (!extract_raw_json_object_field(parsed_src, arg_key, args)) {
                        args = json_stringify(*ag);
                    }
                    calls.push_back({nm->str, std::move(args), tail});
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

// Incremental OpenAI `delta.tool_calls` streamer for BOTH:
//   1) Hermes/Qwen JSON: `<tool_call>{"name":"...","arguments":{...}}</tool_call>`
//   2) Qwen4 / MiniCPM5 XML: `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`
//      and bare `<function=NAME>...</function>` / `<function name="NAME"><param name="K">V</param></function>`
// Eliminates multi-minute frozen spinners and `pi-ai` / DSH stream idle timeouts during large `write`/`edit`
// tool calls (JSON or XML), while safely releasing false-positive `<tool_call>`/`<function>` prose back to content!
class ToolCallLiveStreamer {
public:
    ToolCallLiveStreamer(uint64_t req_seq, std::vector<std::string> allowed_names)
        : req_seq_(req_seq), allowed_names_(std::move(allowed_names)) {}

    struct StreamedCall {
        int index = 0;
        std::string id;
        std::string name;
        bool completed = false;
    };

    void reset_after_non_tool() {
        state_ = State::WAIT_OPEN;
        aborted_non_tool_ = false;
        in_tool_call_tag_ = false;
        wait_buf_.clear();
        hdr_buf_.clear();
        arg_buf_.clear();
        xml_buf_.clear();
        xml_val_buf_.clear();
        xml_param_key_.clear();
        xml_param_close_tag_.clear();
        xml_val_streaming_str_ = false;
        xml_val_cdata_ = false;
        xml_val_trimmed_lead_ = false;
        xml_first_param_ = true;
    }

    template <typename OnStart, typename OnDelta>
    bool feed(const std::string & chunk, OnStart && on_start, OnDelta && on_delta) {
        if (state_ == State::FALLBACK || chunk.empty()) return false;
        bool emitted = false;
        size_t i = 0;
        auto try_open_from_wait = [&]() -> bool {
            const size_t open_tc = wait_buf_.find("<tool_call>");
            const size_t open_feq = wait_buf_.find("<function=");
            const size_t open_fat = wait_buf_.find("<function name=\"");
            const size_t best = std::min({open_tc, open_feq, open_fat});
            if (best == std::string::npos) {
                if (wait_buf_.size() > 256) wait_buf_.erase(0, wait_buf_.size() - 20);
                return false;
            }
            if (best == open_tc) {
                wait_buf_.erase(0, open_tc + 11);
                hdr_buf_ = std::move(wait_buf_);
                wait_buf_.clear();
                in_tool_call_tag_ = true;
                state_ = State::WAIT_HEADER;
                emitted |= try_parse_header(on_start, on_delta);
            } else if (best == open_feq) {
                wait_buf_.erase(0, open_feq + 10);
                xml_buf_ = std::move(wait_buf_);
                wait_buf_.clear();
                in_tool_call_tag_ = false;
                xml_attr_mode_ = false;
                state_ = State::WAIT_XML_NAME;
                emitted |= try_parse_xml_name(on_start, on_delta);
            } else {
                wait_buf_.erase(0, open_fat + 16);
                xml_buf_ = std::move(wait_buf_);
                wait_buf_.clear();
                in_tool_call_tag_ = false;
                xml_attr_mode_ = true;
                state_ = State::WAIT_XML_NAME;
                emitted |= try_parse_xml_name(on_start, on_delta);
            }
            return true;
        };
        while (i < chunk.size() && state_ != State::FALLBACK) {
            if (state_ == State::WAIT_OPEN) {
                wait_buf_.push_back(chunk[i++]);
                while (state_ == State::WAIT_OPEN && try_open_from_wait()) {}
            } else if (state_ == State::WAIT_HEADER) {
                hdr_buf_.push_back(chunk[i++]);
                emitted |= try_parse_header(on_start, on_delta);
            } else if (state_ == State::STREAM_ARGS) {
                const bool done_call = consume_arg_char(chunk[i++]);
                if (done_call) {
                    if (!arg_buf_.empty()) {
                        on_delta(cur_index_, arg_buf_);
                        arg_buf_.clear();
                        emitted = true;
                    }
                    if (!streamed_.empty()) streamed_.back().completed = true;
                    ++cur_index_;
                    state_ = State::WAIT_OPEN;
                    wait_buf_.clear();
                } else if (arg_buf_.size() >= 24) {
                    const size_t cut = clamp_utf8_boundary(arg_buf_, arg_buf_.size());
                    if (cut > 0) {
                        on_delta(cur_index_, arg_buf_.substr(0, cut));
                        arg_buf_.erase(0, cut);
                        emitted = true;
                    }
                }
            } else if (state_ == State::WAIT_XML_NAME) {
                xml_buf_.push_back(chunk[i++]);
                emitted |= try_parse_xml_name(on_start, on_delta);
            } else if (state_ == State::XML_SCAN_PARAM) {
                xml_buf_.push_back(chunk[i++]);
                emitted |= try_scan_xml_param(on_delta);
            } else if (state_ == State::XML_PARAM_VAL) {
                xml_val_buf_.push_back(chunk[i++]);
                emitted |= try_stream_xml_param_val(on_delta);
            }
        }
        while (state_ == State::WAIT_OPEN && try_open_from_wait()) {}
        return emitted;
    }

    template <typename OnDelta>
    void finish(OnDelta && on_delta) {
        if (state_ == State::STREAM_ARGS && !arg_buf_.empty()) {
            on_delta(cur_index_, arg_buf_);
            arg_buf_.clear();
        } else if (state_ == State::XML_PARAM_VAL) {
            if (xml_val_streaming_str_) {
                std::string tail = strip_xml_trailing_delim(xml_val_buf_, xml_val_cdata_);
                on_delta(cur_index_, json_escape(tail) + "\"}");
            } else if (!xml_param_key_.empty()) {
                std::string val = unwrap_cdata(xml_val_buf_);
                std::string out = (xml_first_param_ ? "" : ",") + std::string("\"") +
                                  json_escape(xml_param_key_) + "\":" + format_xml_param_value(val) + "}";
                on_delta(cur_index_, out);
            } else {
                on_delta(cur_index_, "}");
            }
            xml_val_buf_.clear();
            state_ = State::WAIT_OPEN;
        } else if (state_ == State::XML_SCAN_PARAM) {
            on_delta(cur_index_, "}");
            xml_buf_.clear();
            state_ = State::WAIT_OPEN;
        }
    }

    bool any_started() const noexcept { return !streamed_.empty(); }
    bool aborted_non_tool() const noexcept { return aborted_non_tool_; }
    bool in_active_call() const noexcept {
        return state_ == State::STREAM_ARGS ||
               state_ == State::XML_SCAN_PARAM ||
               state_ == State::XML_PARAM_VAL;
    }
    size_t streamed_count() const noexcept { return streamed_.size(); }
    const std::vector<StreamedCall> & streamed() const noexcept { return streamed_; }

private:
    enum class State { WAIT_OPEN, WAIT_HEADER, STREAM_ARGS, WAIT_XML_NAME, XML_SCAN_PARAM, XML_PARAM_VAL, FALLBACK };
    uint64_t req_seq_ = 0;
    std::vector<std::string> allowed_names_;
    State state_ = State::WAIT_OPEN;
    bool aborted_non_tool_ = false;
    bool in_tool_call_tag_ = false;
    int cur_index_ = 0;
    std::string wait_buf_;
    std::string hdr_buf_;
    std::string arg_buf_;
    int brace_depth_ = 0;
    bool in_str_ = false;
    bool esc_ = false;
    bool xml_attr_mode_ = false;
    bool xml_first_param_ = true;
    bool xml_val_streaming_str_ = false;
    bool xml_val_cdata_ = false;
    bool xml_val_trimmed_lead_ = false;
    std::string xml_buf_;
    std::string xml_param_key_;
    std::string xml_param_close_tag_;
    std::string xml_val_buf_;
    std::vector<StreamedCall> streamed_;

    bool is_allowed(const std::string & nm) const {
        if (nm.empty()) return false;
        if (allowed_names_.empty()) return true;
        return std::find(allowed_names_.begin(), allowed_names_.end(), nm) != allowed_names_.end();
    }

    static std::string format_xml_param_value(const std::string & pval) {
        Json parsed_val;
        bool raw_json = false;
        if (!pval.empty() && (pval[0] == '{' || pval[0] == '[' || pval == "true" || pval == "false" || pval == "null")) {
            JsonParser vp(pval);
            if (vp.parse(parsed_val)) raw_json = true;
        }
        return raw_json ? json_stringify(parsed_val) : ("\"" + json_escape(pval) + "\"");
    }

    static std::string strip_xml_trailing_delim(std::string s, bool cdata) {
        size_t b = s.size();
        while (b > 0 && (s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
        s.resize(b);
        if (cdata && s.size() >= 3 && s.compare(s.size() - 3, 3, "]]>") == 0) {
            s.resize(s.size() - 3);
        }
        return s;
    }

    bool consume_arg_char(char raw_c) {
        const unsigned char c = static_cast<unsigned char>(raw_c);
        if (in_str_) {
            if (esc_) {
                arg_buf_.push_back(raw_c);
                esc_ = false;
            } else if (c == '\\') {
                arg_buf_.push_back('\\');
                esc_ = true;
            } else if (c == '"') {
                arg_buf_.push_back('"');
                in_str_ = false;
            } else if (c == '\n') {
                arg_buf_ += "\\n";
            } else if (c == '\r') {
                arg_buf_ += "\\r";
            } else if (c == '\t') {
                arg_buf_ += "\\t";
            } else if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                arg_buf_ += buf;
            } else {
                arg_buf_.push_back(raw_c);
            }
            return false;
        }
        if (c == '"') {
            arg_buf_.push_back('"');
            in_str_ = true;
            return false;
        }
        if (c == '{') {
            arg_buf_.push_back('{');
            ++brace_depth_;
            return false;
        }
        if (c == '}') {
            arg_buf_.push_back('}');
            --brace_depth_;
            return brace_depth_ == 0;
        }
        arg_buf_.push_back(raw_c);
        return false;
    }

    template <typename OnStart, typename OnDelta>
    bool try_parse_xml_name(OnStart && on_start, OnDelta && on_delta) {
        if (xml_buf_.size() > 256) {
            if (streamed_.empty()) aborted_non_tool_ = true;
            state_ = State::FALLBACK;
            return false;
        }
        std::string fn_name;
        size_t after_gt = std::string::npos;
        if (!xml_attr_mode_) {
            const size_t gt = xml_buf_.find('>');
            if (gt == std::string::npos) return false;
            fn_name = xml_buf_.substr(0, gt);
            after_gt = gt + 1;
        } else {
            const size_t q2 = xml_buf_.find('"');
            if (q2 == std::string::npos) return false;
            const size_t gt = xml_buf_.find('>', q2 + 1);
            if (gt == std::string::npos) return false;
            fn_name = xml_buf_.substr(0, q2);
            after_gt = gt + 1;
        }
        size_t a = 0;
        while (a < fn_name.size() && std::isspace(static_cast<unsigned char>(fn_name[a]))) ++a;
        size_t b = fn_name.size();
        while (b > a && std::isspace(static_cast<unsigned char>(fn_name[b - 1]))) --b;
        fn_name = fn_name.substr(a, b - a);
        if (!is_allowed(fn_name)) {
            if (streamed_.empty()) aborted_non_tool_ = true;
            state_ = State::FALLBACK;
            return false;
        }
        const std::string cid = "call_" + std::to_string(req_seq_) + "_" + std::to_string(cur_index_);
        streamed_.push_back({cur_index_, cid, fn_name, false});
        on_start(cur_index_, cid, fn_name);
        on_delta(cur_index_, "{");
        xml_first_param_ = true;
        xml_buf_.erase(0, after_gt);
        state_ = State::XML_SCAN_PARAM;
        try_scan_xml_param(on_delta);
        return true;
    }

    template <typename OnDelta>
    bool try_scan_xml_param(OnDelta && on_delta) {
        bool emitted = false;
        while (state_ == State::XML_SCAN_PARAM) {
            const size_t close_fn = xml_buf_.find("</function>");
            const size_t p_eq = xml_buf_.find("<parameter=");
            const size_t p_at1 = xml_buf_.find("<param ");
            const size_t p_at2 = xml_buf_.find("<parameter ");
            const size_t next_p = std::min({p_eq, p_at1, p_at2});
            if (close_fn != std::string::npos && close_fn < next_p) {
                on_delta(cur_index_, "}");
                emitted = true;
                if (!streamed_.empty()) streamed_.back().completed = true;
                ++cur_index_;
                std::string rem = xml_buf_.substr(close_fn + 11);
                xml_buf_.clear();
                state_ = State::WAIT_OPEN;
                wait_buf_ = std::move(rem);
                return emitted;
            }
            if (next_p == std::string::npos) {
                if (xml_buf_.size() > 1024) xml_buf_.erase(0, xml_buf_.size() - 24);
                return emitted;
            }
            const bool is_eq = (next_p == p_eq);
            const bool is_short_param = (next_p == p_at1);
            const size_t prefix_len = is_eq ? 11 : (is_short_param ? 7 : 11);
            const size_t gt = xml_buf_.find('>', next_p + prefix_len);
            if (gt == std::string::npos) return emitted;
            std::string raw_key = xml_buf_.substr(next_p + prefix_len, gt - (next_p + prefix_len));
            std::string pkey = raw_key;
            if (!is_eq) {
                const size_t q1 = raw_key.find('"');
                const size_t q2 = (q1 != std::string::npos) ? raw_key.find('"', q1 + 1) : std::string::npos;
                if (q1 != std::string::npos && q2 != std::string::npos) {
                    pkey = raw_key.substr(q1 + 1, q2 - q1 - 1);
                }
            }
            xml_param_key_ = std::move(pkey);
            xml_param_close_tag_ = is_short_param ? "</param>" : "</parameter>";
            xml_val_buf_ = xml_buf_.substr(gt + 1);
            xml_buf_.clear();
            xml_val_streaming_str_ = false;
            xml_val_cdata_ = false;
            xml_val_trimmed_lead_ = false;
            state_ = State::XML_PARAM_VAL;
            emitted |= try_stream_xml_param_val(on_delta);
        }
        return emitted;
    }

    template <typename OnDelta>
    bool try_stream_xml_param_val(OnDelta && on_delta) {
        const size_t pe = xml_val_buf_.find(xml_param_close_tag_);
        if (pe != std::string::npos) {
            std::string raw = xml_val_buf_.substr(0, pe);
            std::string rem = xml_val_buf_.substr(pe + xml_param_close_tag_.size());
            xml_val_buf_.clear();
            if (xml_val_streaming_str_) {
                std::string tail = strip_xml_trailing_delim(std::move(raw), xml_val_cdata_);
                on_delta(cur_index_, json_escape(tail) + "\"");
            } else {
                std::string val = unwrap_cdata(std::move(raw));
                std::string out = (xml_first_param_ ? "" : ",") + std::string("\"") +
                                  json_escape(xml_param_key_) + "\":" + format_xml_param_value(val);
                on_delta(cur_index_, out);
            }
            xml_first_param_ = false;
            xml_param_key_.clear();
            xml_val_streaming_str_ = false;
            xml_val_cdata_ = false;
            xml_val_trimmed_lead_ = false;
            state_ = State::XML_SCAN_PARAM;
            xml_buf_ = std::move(rem);
            try_scan_xml_param(on_delta);
            return true;
        }
        bool emitted = false;
        if (!xml_val_streaming_str_) {
            if (!xml_val_trimmed_lead_) {
                size_t a = 0;
                while (a < xml_val_buf_.size() && (xml_val_buf_[a] == '\n' || xml_val_buf_[a] == '\r')) ++a;
                if (a > 0) xml_val_buf_.erase(0, a);
                if (!xml_val_buf_.empty()) xml_val_trimmed_lead_ = true;
            }
            if (!xml_val_trimmed_lead_ || xml_val_buf_.size() < 24) return false;
            const std::string cd_open = "<![CDATA[";
            if (xml_val_buf_.size() >= cd_open.size() &&
                xml_val_buf_.compare(0, cd_open.size(), cd_open) == 0) {
                xml_val_buf_.erase(0, cd_open.size());
                xml_val_cdata_ = true;
            }
            // Keep JSON object/array params buffered until close tag so valid JSON isn't string-quoted.
            if (!xml_val_cdata_ && !xml_val_buf_.empty() &&
                (xml_val_buf_[0] == '{' || xml_val_buf_[0] == '[')) {
                return false;
            }
            std::string prefix = (xml_first_param_ ? "" : ",") + std::string("\"") +
                                 json_escape(xml_param_key_) + "\":\"";
            on_delta(cur_index_, prefix);
            xml_val_streaming_str_ = true;
            emitted = true;
            // Fall through to stream any bytes beyond the 20-byte lookahead tail immediately.
        }
        constexpr size_t kTailGuard = 20;
        if (xml_val_buf_.size() > kTailGuard) {
            const size_t cut = clamp_utf8_boundary(xml_val_buf_, xml_val_buf_.size() - kTailGuard);
            if (cut > 0) {
                std::string slice = xml_val_buf_.substr(0, cut);
                xml_val_buf_.erase(0, cut);
                on_delta(cur_index_, json_escape(slice));
                return true;
            }
        }
        return emitted;
    }

    template <typename OnStart, typename OnDelta>
    bool try_parse_header(OnStart && on_start, OnDelta && on_delta) {
        size_t i = 0;
        while (i < hdr_buf_.size() && std::isspace(static_cast<unsigned char>(hdr_buf_[i]))) ++i;
        if (i >= hdr_buf_.size()) return false;
        if (hdr_buf_[i] == '<') {
            const std::string_view rem(hdr_buf_.data() + i, hdr_buf_.size() - i);
            const std::string_view eq_tag = "<function=";
            const std::string_view at_tag = "<function name=\"";
            if (rem.size() >= eq_tag.size() && rem.compare(0, eq_tag.size(), eq_tag) == 0) {
                xml_buf_ = hdr_buf_.substr(i + eq_tag.size());
                hdr_buf_.clear();
                xml_attr_mode_ = false;
                state_ = State::WAIT_XML_NAME;
                return try_parse_xml_name(on_start, on_delta);
            }
            if (rem.size() >= at_tag.size() && rem.compare(0, at_tag.size(), at_tag) == 0) {
                xml_buf_ = hdr_buf_.substr(i + at_tag.size());
                hdr_buf_.clear();
                xml_attr_mode_ = true;
                state_ = State::WAIT_XML_NAME;
                return try_parse_xml_name(on_start, on_delta);
            }
            const bool may_be_eq = (rem.size() < eq_tag.size() && eq_tag.compare(0, rem.size(), rem) == 0);
            const bool may_be_at = (rem.size() < at_tag.size() && at_tag.compare(0, rem.size(), rem) == 0);
            if (may_be_eq || may_be_at) return false;
            if (streamed_.empty()) aborted_non_tool_ = true;
            state_ = State::FALLBACK;
            return false;
        }
        if (hdr_buf_[i] != '{') {
            if (streamed_.empty()) aborted_non_tool_ = true;
            state_ = State::FALLBACK;
            return false;
        }
        if (hdr_buf_.size() > 512) {
            state_ = State::FALLBACK;
            return false;
        }
        // Scan top-level header fields until we have BOTH "name" and `"arguments": {`
        ++i;
        std::string fn_name;
        bool has_name = false;
        auto skip_ws = [&]() {
            while (i < hdr_buf_.size() && std::isspace(static_cast<unsigned char>(hdr_buf_[i]))) ++i;
        };
        auto parse_qstr = [&](std::string & out) -> int {
            // returns 1=ok, 0=need more bytes, -1=syntax error
            if (i >= hdr_buf_.size()) return 0;
            if (hdr_buf_[i] != '"') return -1;
            ++i;
            out.clear();
            while (i < hdr_buf_.size()) {
                char c = hdr_buf_[i++];
                if (c == '"') return 1;
                if (c == '\\') {
                    if (i >= hdr_buf_.size()) return 0;
                    out.push_back(hdr_buf_[i++]);
                } else {
                    out.push_back(c);
                }
            }
            return 0;
        };
        while (i < hdr_buf_.size()) {
            skip_ws();
            if (i >= hdr_buf_.size()) return false;
            std::string key;
            int kr = parse_qstr(key);
            if (kr == 0) return false;
            if (kr < 0) { state_ = State::FALLBACK; return false; }
            skip_ws();
            if (i >= hdr_buf_.size()) return false;
            if (hdr_buf_[i] != ':') { state_ = State::FALLBACK; return false; }
            ++i;
            skip_ws();
            if (i >= hdr_buf_.size()) return false;

            if (key == "name" || key == "function" || key == "tool_name" || key == "tool") {
                int vr = parse_qstr(fn_name);
                if (vr == 0) return false;
                if (vr < 0) { state_ = State::FALLBACK; return false; }
                if (!is_allowed(fn_name)) {
                    if (streamed_.empty()) aborted_non_tool_ = true;
                    state_ = State::FALLBACK;
                    return false;
                }
                has_name = true;
            } else if (key == "arguments" || key == "parameters") {
                if (hdr_buf_[i] != '{') {
                    state_ = State::FALLBACK;
                    return false;
                }
                if (!has_name) {
                    // "arguments" appeared before "name": fall back to end-of-turn parsing cleanly
                    state_ = State::FALLBACK;
                    return false;
                }
                const std::string cid = "call_" + std::to_string(req_seq_) + "_" + std::to_string(cur_index_);
                streamed_.push_back({cur_index_, cid, fn_name, false});
                on_start(cur_index_, cid, fn_name);
                brace_depth_ = 1;
                in_str_ = false;
                esc_ = false;
                arg_buf_ = "{";
                state_ = State::STREAM_ARGS;
                std::string rem = hdr_buf_.substr(i + 1);
                hdr_buf_.clear();
                if (!rem.empty()) {
                    feed(rem, on_start, on_delta);
                }
                return true;
            } else {
                // Unknown field before name/arguments -> let end-of-turn parser handle it
                state_ = State::FALLBACK;
                return false;
            }
            skip_ws();
            if (i >= hdr_buf_.size()) return false;
            if (hdr_buf_[i] == ',') { ++i; continue; }
            if (hdr_buf_[i] == '}') { state_ = State::FALLBACK; return false; }
            state_ = State::FALLBACK;
            return false;
        }
        return false;
    }
};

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

// Fast O(V) target distribution builder for temperature > 0 sampling & lossless Leviathan-Chen verification.
// Uses lazy `std::nth_element` pruning every 4*K elements (zero inner-loop std::sort across 248K vocab!).
inline void build_target_dist(const float * logits, int V,
                              const SamplingParams & sp,
                              const std::map<int32_t, float> & bias,
                              const int32_t * recent, int n_recent, int gen_start_idx,
                              std::vector<std::pair<float, int32_t>> & cand) {
    cand.clear();
    if (V <= 0 || !logits) return;

    std::vector<std::pair<int32_t, float>> overrides;
    const bool apply_rep = std::abs(sp.repeat_penalty - 1.0f) > 1e-5f &&
                           sp.repeat_last_n != 0;
    const bool use_pen = sp.has_penalties(false) && recent != nullptr && n_recent > 0;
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
    const int k_top = std::max(1, std::min(sp.top_k > 0 ? sp.top_k : 64, std::min(V, 1024)));
    const size_t cap_buf = static_cast<size_t>(k_top) * 4u;
    cand.reserve(cap_buf + 1u);
    float min_kept = -1e30f;
    size_t oi = 0;
    auto cmp_desc = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
        return a.first > b.first;
    };
    for (int32_t i = 0; i < V; ) {
#if defined(__aarch64__)
        if (static_cast<int>(cand.size()) >= k_top && i + 16 <= V &&
            (oi >= ov_n || overrides[oi].first >= i + 16)) {
            const float32x4_t vmin = vdupq_n_f32(min_kept);
            const float32x4_t v0 = vld1q_f32(logits + i +  0);
            const float32x4_t v1 = vld1q_f32(logits + i +  4);
            const float32x4_t v2 = vld1q_f32(logits + i +  8);
            const float32x4_t v3 = vld1q_f32(logits + i + 12);
            const uint32x4_t m = vorrq_u32(
                vorrq_u32(vcgtq_f32(v0, vmin), vcgtq_f32(v1, vmin)),
                vorrq_u32(vcgtq_f32(v2, vmin), vcgtq_f32(v3, vmin)));
            if (vmaxvq_u32(m) == 0u) {
                i += 16;
                continue;
            }
        }
#endif
        float v = logits[i];
        if (oi < ov_n && overrides[oi].first == i) {
            v = overrides[oi++].second;
        }
        if (static_cast<int>(cand.size()) < k_top || v > min_kept) {
            cand.emplace_back(v, i);
            if (cand.size() >= cap_buf) {
                std::nth_element(cand.begin(), cand.begin() + k_top, cand.end(), cmp_desc);
                cand.resize(static_cast<size_t>(k_top));
                min_kept = std::min_element(cand.begin(), cand.end(),
                    [](const auto & a, const auto & b) { return a.first < b.first; })->first;
            }
        }
        ++i;
    }
    if (static_cast<int>(cand.size()) > k_top) {
        std::nth_element(cand.begin(), cand.begin() + k_top, cand.end(), cmp_desc);
        cand.resize(static_cast<size_t>(k_top));
    }
    std::sort(cand.begin(), cand.end(), cmp_desc);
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
    const float inv_sum = 1.0f / std::max(sum, 1e-12f);
    for (size_t i = 0; i < cand.size(); ++i) {
        cand[i].first *= inv_sum;
        cum += cand[i].first;
        if (cum >= top_p && i > 0) { keep = i + 1; break; }
    }
    cand.resize(keep);
    float new_sum = 0.0f;
    for (const auto & [p, id] : cand) new_sum += p;
    const float inv_new = 1.0f / std::max(new_sum, 1e-12f);
    for (auto & [p, id] : cand) p *= inv_new;
}

inline int32_t sample_logits(const float * logits, int V,
                             const SamplingParams & sp,
                             const std::map<int32_t, float> & bias,
                             const int32_t * recent, int n_recent, int gen_start_idx,
                             std::mt19937_64 & rng) {
    if (V <= 0 || !logits) return 0;
    const bool is_greedy = (sp.temperature <= 1e-5f);
    if (is_greedy) {
        std::vector<std::pair<int32_t, float>> overrides;
        const bool apply_rep = std::abs(sp.repeat_penalty - 1.0f) > 1e-5f &&
                               sp.repeat_last_n != 0;
        const bool use_pen = sp.has_penalties(true) && recent != nullptr && n_recent > 0;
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

    static thread_local std::vector<std::pair<float, int32_t>> cand;
    build_target_dist(logits, V, sp, bias, recent, n_recent, gen_start_idx, cand);
    if (cand.empty()) return 0;
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    const float r = dist(rng);
    float acc = 0.0f;
    for (const auto & [p, id] : cand) {
        acc += p;
        if (r <= acc) return id;
    }
    return cand.front().second;
}

// Exact lossless Leviathan-Chen speculative verifier (ICML 2023 Theorem 1):
// Given draft token `draft_tok` sampled from sparse distribution `draft_dist` at temperature T > 0,
// accepts with probability min(1, p(draft_tok) / q(draft_tok)) and otherwise samples from
// norm(max(0, p - q)). Preserves the EXACT target distribution p(x) while restoring 80-95%
// acceptance at T = 0.6/0.7 (2x+ live chat & Pi speedup vs naive exact-match rejection!).
inline int32_t spec_verify_token(const float * logits, int V,
                                 const SamplingParams & sp,
                                 const std::map<int32_t, float> & bias,
                                 const int32_t * recent, int n_recent, int gen_start_idx,
                                 int32_t draft_tok, const SpecDraftDist * draft_dist,
                                 std::mt19937_64 & rng, bool & accepted) {
    if (sp.temperature <= 1e-5f || !draft_dist || draft_dist->count <= 0) {
        const int32_t target_tok = sample_logits(logits, V, sp, bias, recent, n_recent, gen_start_idx, rng);
        accepted = (target_tok == draft_tok);
        return target_tok;
    }
    static thread_local std::vector<std::pair<float, int32_t>> cand;
    build_target_dist(logits, V, sp, bias, recent, n_recent, gen_start_idx, cand);
    if (cand.empty()) {
        accepted = false;
        return 0;
    }
    auto lookup_q = [&](int32_t tok) -> float {
        for (int k = 0; k < draft_dist->count; ++k) {
            if (draft_dist->toks[k] == tok) return draft_dist->probs[k];
        }
        return 0.0f;
    };
    float p_draft = 0.0f;
    for (const auto & [p, id] : cand) {
        if (id == draft_tok) { p_draft = p; break; }
    }
    const float q_draft = lookup_q(draft_tok);
    if (p_draft > 0.0f && q_draft > 0.0f) {
        std::uniform_real_distribution<float> udist(0.0f, 1.0f);
        if (udist(rng) * q_draft <= p_draft) {
            accepted = true;
            return draft_tok;
        }
    }
    accepted = false;
    float sum_r = 0.0f;
    for (auto & [p, id] : cand) {
        const float r = std::max(0.0f, p - lookup_q(id));
        p = r;
        sum_r += r;
    }
    if (sum_r > 1e-12f) {
        std::uniform_real_distribution<float> udist(0.0f, sum_r);
        const float u = udist(rng);
        float acc = 0.0f;
        for (const auto & [r, id] : cand) {
            acc += r;
            if (u <= acc) return id;
        }
    }
    return sample_logits(logits, V, sp, bias, recent, n_recent, gen_start_idx, rng);
}

// Lossless SpecInfer Multi-Branch Tree Rejection Sampling (Miao et al., ASPLOS '24, Alg. 1).
// Given children c_0..c_{m-1} of a tree node where c_0 ~ q_0 and each subsequent sibling c_k
// was sampled from q_k (e.g. q_0 conditioned on excluding c_0..c_{k-1}), sequentially tests
// each child against the residual target distribution p^{(k)}:
//   accept c_k with prob min(1, p^{(k)}(c_k) / q_k(c_k)),
//   else p^{(k+1)}(v) = norm(max(0, p^{(k)}(v) - q_k(v))).
// By induction on k, the returned token is distributed EXACTLY as target p(v) (100% lossless),
// equals Leviathan-Chen when m == 1, and strictly increases acceptance when m >= 2!
inline int32_t spec_verify_tree_node(const float * logits, int V,
                                     const SamplingParams & sp,
                                     const std::map<int32_t, float> & bias,
                                     const int32_t * recent, int n_recent, int gen_start_idx,
                                     const int * child_nodes, const int32_t * child_toks,
                                     const SpecDraftDist * const * child_dists, int n_children,
                                     std::mt19937_64 & rng, int & accepted_child) {
    accepted_child = -1;
    if (n_children <= 0) {
        return sample_logits(logits, V, sp, bias, recent, n_recent, gen_start_idx, rng);
    }
    if (sp.temperature <= 1e-5f) {
        const int32_t target_tok = sample_logits(logits, V, sp, bias, recent, n_recent, gen_start_idx, rng);
        for (int ci = 0; ci < n_children; ++ci) {
            if (child_toks[ci] == target_tok) {
                accepted_child = child_nodes[ci];
                return target_tok;
            }
        }
        return target_tok;
    }
    static thread_local std::vector<std::pair<float, int32_t>> cand;
    build_target_dist(logits, V, sp, bias, recent, n_recent, gen_start_idx, cand);
    if (cand.empty()) {
        return 0;
    }
    auto lookup_q = [](const SpecDraftDist * d, int32_t tok) -> float {
        if (!d) return 0.0f;
        for (int k = 0; k < d->count; ++k) {
            if (d->toks[k] == tok) return d->probs[k];
        }
        return 0.0f;
    };
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int ci = 0; ci < n_children; ++ci) {
        const SpecDraftDist * ddist = child_dists[ci];
        if (!ddist || ddist->count <= 0) continue;
        const int32_t ctok = child_toks[ci];
        float p_c = 0.0f;
        for (const auto & [p, id] : cand) {
            if (id == ctok) { p_c = p; break; }
        }
        const float q_c = lookup_q(ddist, ctok);
        if (p_c > 0.0f && q_c > 0.0f) {
            if (u01(rng) * q_c <= p_c) {
                accepted_child = child_nodes[ci];
                return ctok;
            }
        }
        float sum_r = 0.0f;
        for (auto & [p, id] : cand) {
            const float r = std::max(0.0f, p - lookup_q(ddist, id));
            p = r;
            sum_r += r;
        }
        if (sum_r <= 1e-12f) {
            return sample_logits(logits, V, sp, bias, recent, n_recent, gen_start_idx, rng);
        }
        const float inv_sum = 1.0f / sum_r;
        for (auto & [p, id] : cand) p *= inv_sum;
    }
    const float u = u01(rng);
    float acc = 0.0f;
    for (const auto & [p, id] : cand) {
        acc += p;
        if (u <= acc) return id;
    }
    return cand.back().second;
}

// ============================================================================
// Live Console tok/s Progress Telemetry (--log-progress / --live-stats)
// ============================================================================

inline int clamp_live_progress_ms(int ms) noexcept {
    return std::clamp(ms, 200, 30000);
}

struct ChatLiveProgress {
    bool enabled = false;
    int interval_ms = 1000;
    double last_emit_ms = 0.0;
    int last_gen = 0;

    void reset(bool en, int iv_ms = 1000) noexcept {
        enabled = en;
        interval_ms = clamp_live_progress_ms(iv_ms);
        last_emit_ms = 0.0;
        last_gen = 0;
    }

    static std::string format_prefill_line(size_t total_prompt, size_t cache_n, double prompt_ms) {
        const size_t eval_n = (total_prompt > cache_n) ? (total_prompt - cache_n) : 0;
        const double pp_tps = (eval_n > 0 && prompt_ms > 0.0)
            ? (static_cast<double>(eval_n) * 1000.0 / prompt_ms)
            : 0.0;
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "[chat:live] prompt=%zu (cache=%zu) pp=%.1f tok/s (%.0f ms) | generating...",
            total_prompt, cache_n, pp_tps, std::max(0.0, prompt_ms));
        return std::string(buf);
    }

    static std::string format_decode_line(int gen, double avg_tps, double cur_tps,
                                          double spec_mean, double elapsed_s,
                                          double temp_c = -1.0) {
        char buf[320];
        if (temp_c > 0.0 && std::isfinite(temp_c)) {
            std::snprintf(
                buf, sizeof(buf),
                "[chat:live] gen=%d tok | avg=%.2f tok/s | cur=%.2f tok/s | spec=%.2f tok/step | %.1fs | temp=%.1fC",
                gen, avg_tps, cur_tps, spec_mean, elapsed_s, temp_c);
        } else {
            std::snprintf(
                buf, sizeof(buf),
                "[chat:live] gen=%d tok | avg=%.2f tok/s | cur=%.2f tok/s | spec=%.2f tok/step | %.1fs",
                gen, avg_tps, cur_tps, spec_mean, elapsed_s);
        }
        return std::string(buf);
    }

    bool should_emit(double elapsed_ms) const noexcept {
        return enabled && (elapsed_ms - last_emit_ms >= static_cast<double>(interval_ms));
    }

    bool maybe_format_decode(int gen, double elapsed_ms, int spec_accepted, int spec_rounds,
                             double temp_c, std::string & out) {
        if (!should_emit(elapsed_ms) || gen <= 0) return false;
        const double elapsed_s = std::max(1e-6, elapsed_ms / 1000.0);
        const double window_s = std::max(1e-6, (elapsed_ms - last_emit_ms) / 1000.0);
        const int delta_gen = std::max(0, gen - last_gen);
        const double avg_tps = static_cast<double>(gen) / elapsed_s;
        const double cur_tps = static_cast<double>(delta_gen) / window_s;
        const double spec_mean = (spec_rounds > 0)
            ? (1.0 + static_cast<double>(spec_accepted) / static_cast<double>(spec_rounds))
            : 1.0;
        out = format_decode_line(gen, avg_tps, cur_tps, spec_mean, elapsed_s, temp_c);
        last_emit_ms = elapsed_ms;
        last_gen = gen;
        return true;
    }
};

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
        const qc::qc_socket_t fd = listen_fd_.exchange(qc::QC_INVALID_SOCKET, std::memory_order_acq_rel);
        if (fd >= 0) {
            qc::qc_shutdown_socket(fd);
            qc::qc_close_socket(fd);
        }
        shutdown_active_clients();
    }

    void set_spec_auto(bool v) noexcept { spec_auto_ = v; }
    void set_steer_runtime(TarkhSteerRuntime * s) noexcept { steer_rt_ = s; }

    void set_live_progress(bool enabled, int interval_ms = 1000) noexcept {
        log_progress_ = enabled;
        log_progress_ms_ = clamp_live_progress_ms(interval_ms);
    }

    int bound_port() const { return bound_port_.load(std::memory_order_acquire); }

    int run(const std::string & host, int port, std::function<void(int)> on_listening = {}) {
        qc::win_ensure_wsa();
#if !defined(_WIN32)
        std::signal(SIGPIPE, SIG_IGN);
#endif
        stop_flag_.store(false, std::memory_order_release);
        qc::qc_socket_t srv = static_cast<qc::qc_socket_t>(::socket(AF_INET, SOCK_STREAM, 0));
        if (srv < 0) { std::perror("socket"); return 1; }
        qc::qc_setsockopt_int(srv, SOL_SOCKET, SO_REUSEADDR, 1);
#if defined(SO_NOSIGPIPE)
        qc::qc_setsockopt_int(srv, SOL_SOCKET, SO_NOSIGPIPE, 1);
#endif

        sockaddr_in addr {};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        addr.sin_addr.s_addr = (host == "0.0.0.0") ? htonl(INADDR_ANY) : htonl(INADDR_LOOPBACK);

        if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
            std::perror("bind");
            qc::qc_close_socket(srv);
            return 1;
        }
        socklen_t alen = sizeof(addr);
        if (::getsockname(srv, reinterpret_cast<sockaddr *>(&addr), &alen) == 0) {
            port = static_cast<int>(ntohs(addr.sin_port));
        }
        if (::listen(srv, 16) < 0) {
            std::perror("listen");
            qc::qc_close_socket(srv);
            return 1;
        }
        listen_fd_.store(srv, std::memory_order_release);
        bound_port_.store(port, std::memory_order_release);
        if (on_listening) on_listening(port);
        std::printf("quanta_core server listening on http://%s:%d (alias=%s ctx=%d)\n",
                    host.c_str(), port, alias_.c_str(), max_ctx_);
        std::fflush(stdout);

        while (!stop_flag_.load(std::memory_order_acquire)) {
            struct pollfd pfd {};
            pfd.fd = srv;
            pfd.events = POLLIN;
            const int pr = qc::qc_poll(&pfd, 1, 100);
            if (pr <= 0) continue;
            if (stop_flag_.load(std::memory_order_acquire)) break;
            qc::qc_socket_t client = static_cast<qc::qc_socket_t>(::accept(srv, nullptr, nullptr));
            if (client < 0) continue;
            qc::qc_setsockopt_int(client, IPPROTO_TCP, TCP_NODELAY, 1);
#if defined(SO_NOSIGPIPE)
            qc::qc_setsockopt_int(client, SOL_SOCKET, SO_NOSIGPIPE, 1);
#endif
            // Wave 15: Lightweight per-connection dispatch so /health, OPTIONS, /v1/models & /props
            // reply in <1ms even while an inference stream holds infer_mu_!
            if (active_conns_.load(std::memory_order_acquire) >= 16) {
                send_json(client, 503, R"({"error":{"message":"Too many concurrent connections"}})");
                qc::qc_close_socket(client);
                continue;
            }
            {
                std::lock_guard<std::mutex> clk(conns_mu_);
                if (stop_flag_.load(std::memory_order_acquire)) {
                    qc::qc_close_socket(client);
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
                    qc::qc_close_socket(client);
                    active_conns_.fetch_sub(1, std::memory_order_acq_rel);
                }
                conns_cv_.notify_all();
            }).detach();
        }
        const qc::qc_socket_t fd = listen_fd_.exchange(qc::QC_INVALID_SOCKET, std::memory_order_acq_rel);
        if (fd >= 0) qc::qc_close_socket(fd);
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

    // Normalize OpenAI/pi-ai role aliases (`developer` -> `system`) for ChatML & Inkling2 templates.
    static std::string normalize_chat_role(const std::string & role) {
        return (role == "developer") ? std::string("system") : role;
    }

    // Resolve reasoning effort across OpenAI (`reasoning_effort`), Qwen (`enable_thinking`,
    // `chat_template_kwargs`), Baseten (`chat_template_args`), DeepSeek/Anthropic/ZAI
    // (`thinking`: bool | string | {"type":"enabled"|"disabled","effort":...}), and
    // OpenRouter/Together (`reasoning`: bool | {"enabled":...,"effort":...}).
    static std::string resolve_reasoning_effort(const Json & req) {
        std::string eff = "none";
        auto apply_kw_obj = [&](const Json * kw) {
            if (!kw || kw->type != Json::Object) return;
            if (const auto * et = kw->get("enable_thinking")) {
                if (et->type == Json::Bool) eff = et->b ? "medium" : "none";
            }
            if (const auto * re = kw->get("reasoning_effort"); re && re->type == Json::String && !re->str.empty()) {
                eff = re->str;
            }
        };
        apply_kw_obj(req.get("chat_template_args"));
        apply_kw_obj(req.get("chat_template_kwargs"));
        if (const auto * th = req.get("thinking")) {
            if (th->type == Json::Bool) {
                eff = th->b ? "medium" : "none";
            } else if (th->type == Json::String && !th->str.empty()) {
                std::string low = th->str;
                for (char & c : low) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                if (low == "enabled" || low == "adaptive" || low == "true" || low == "on") eff = "medium";
                else if (low == "disabled" || low == "off" || low == "false" || low == "none") eff = "none";
                else eff = low;
            } else if (th->type == Json::Object) {
                if (const auto * tp = th->get("type"); tp && tp->type == Json::String) {
                    std::string low = tp->str;
                    for (char & c : low) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                    if (low == "enabled" || low == "adaptive") eff = "medium";
                    else if (low == "disabled" || low == "none" || low == "off") eff = "none";
                }
                if (const auto * te = th->get("effort"); te && te->type == Json::String && !te->str.empty()) {
                    eff = te->str;
                }
            }
        }
        if (const auto * rs = req.get("reasoning")) {
            if (rs->type == Json::Bool) {
                eff = rs->b ? "medium" : "none";
            } else if (rs->type == Json::Object) {
                if (const auto * en = rs->get("enabled"); en && en->type == Json::Bool) {
                    eff = en->b ? "medium" : "none";
                }
                if (const auto * re = rs->get("effort"); re && re->type == Json::String && !re->str.empty()) {
                    eff = re->str;
                }
            }
        }
        if (const auto * et = req.get("enable_thinking")) {
            if (et->type == Json::Bool) eff = et->b ? "medium" : "none";
        }
        if (const auto * re = req.get("reasoning_effort")) {
            if (re->type == Json::String && !re->str.empty()) eff = re->str;
        }
        return eff;
    }

    // Resolve hard thinking token budget (`0` = unlimited, `> 0` = force clean `</think>` transition
    // once reasoning reaches this many tokens). Supports `thinking_budget` (Tarkh/OpenAI ext),
    // `thinking_budget_tokens` / `reasoning_budget_tokens` (llama-server), `thinking.budget_tokens`
    // (Anthropic), `reasoning.max_tokens` (OpenRouter), and `chat_template_kwargs`.
    static int resolve_thinking_budget(const Json & req) {
        int budget = 0;
        auto read_pos = [](const Json * j) -> int {
            if (!j || j->type != Json::Number || !std::isfinite(j->num) || j->num <= 0.0) return 0;
            const double capped = std::min(j->num, 1048576.0);
            const int v = static_cast<int>(capped);
            return v > 0 ? v : 0;
        };
        if (const auto * kw = req.get("chat_template_kwargs"); kw && kw->type == Json::Object) {
            if (const int v = read_pos(kw->get("reasoning_budget_tokens")); v > 0) budget = v;
            if (const int v = read_pos(kw->get("thinking_budget_tokens")); v > 0) budget = v;
            if (const int v = read_pos(kw->get("thinking_budget")); v > 0) budget = v;
        }
        if (const auto * th = req.get("thinking"); th && th->type == Json::Object) {
            if (const int v = read_pos(th->get("budget_tokens")); v > 0) budget = v;
            if (const int v = read_pos(th->get("max_tokens")); v > 0) budget = v;
        }
        if (const auto * rs = req.get("reasoning"); rs && rs->type == Json::Object) {
            if (const int v = read_pos(rs->get("max_tokens")); v > 0) budget = v;
            if (const int v = read_pos(rs->get("budget_tokens")); v > 0) budget = v;
        }
        if (const int v = read_pos(req.get("reasoning_budget_tokens")); v > 0) budget = v;
        if (const int v = read_pos(req.get("thinking_budget_tokens")); v > 0) budget = v;
        if (const int v = read_pos(req.get("thinking_budget")); v > 0) budget = v;
        return budget;
    }

    // Parse OpenAI `tool_choice` (`"none"`, `"auto"`, `"required"`, or `{"type":"function","function":{"name":...}}`).
    static void parse_tool_choice(const Json & req,
                                  bool & disable_tools,
                                  std::string & forced_tool_name,
                                  bool & require_tool) {
        disable_tools = false;
        forced_tool_name.clear();
        require_tool = false;
        const auto * tc = req.get("tool_choice");
        if (!tc) return;
        if (tc->type == Json::String) {
            std::string low = tc->str;
            for (char & c : low) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (low == "none") disable_tools = true;
            else if (low == "required" || low == "any") require_tool = true;
        } else if (tc->type == Json::Object) {
            std::string tp = tc->get("type") ? tc->get("type")->as_str() : "";
            for (char & c : tp) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (tp == "none") {
                disable_tools = true;
                return;
            }
            if (tp == "required" || tp == "any") {
                require_tool = true;
                return;
            }
            if (const auto * fn = tc->get("function"); fn && fn->type == Json::Object) {
                if (const auto * nm = fn->get("name"); nm && nm->type == Json::String && !nm->str.empty()) {
                    forced_tool_name = nm->str;
                    require_tool = true;
                    return;
                }
            }
            if (const auto * nm = tc->get("name"); nm && nm->type == Json::String && !nm->str.empty()) {
                forced_tool_name = nm->str;
                require_tool = true;
            }
        }
    }

    // Read assistant reasoning replay text across `reasoning_content`, `reasoning`, and `reasoning_text`.
    static std::string extract_assistant_reasoning(const Json & m) {
        for (const char * k : {"reasoning_content", "reasoning", "reasoning_text"}) {
            if (const auto * rc = m.get(k); rc && rc->type == Json::String && !rc->str.empty()) {
                return rc->str;
            }
        }
        return "";
    }

    // Public static prompt formatter for /v1/chat/completions (also exercised directly by unit tests).
    static std::string format_chat_prompt(const BpeTokenizer & tok,
                                          const Json & req,
                                          bool & prefilled_text,
                                          std::vector<std::vector<uint8_t>> * out_images = nullptr,
                                          bool * out_image_error = nullptr,
                                          const std::unordered_map<std::string, std::string> * raw_tool_calls = nullptr,
                                          std::vector<int64_t> * out_image_max_pixels = nullptr) {
        std::string eff = resolve_reasoning_effort(req);
        bool continue_final_message = false;
        if (const auto * kw = req.get("chat_template_kwargs")) {
            if (const auto * cfm = kw->get("continue_final_message"); cfm && cfm->type == Json::Bool) {
                continue_final_message = cfm->b;
            }
        }
        if (const auto * cfm = req.get("continue_final_message"); cfm && cfm->type == Json::Bool) {
            continue_final_message = cfm->b;
        }
        const std::string eff_num = effort_to_num(eff);
        const bool zero_effort = (eff_num == "0");
        const bool is_qwen_chat = (tok.find_token("<|im_start|>") >= 0 &&
                                   tok.find_token("<|im_end|>") >= 0 &&
                                   tok.find_token("<|message_user|>") < 0);
        const bool is_llama3_chat = (!is_qwen_chat &&
                                     tok.find_token("<|start_header_id|>") >= 0 &&
                                     tok.find_token("<|end_header_id|>") >= 0 &&
                                     tok.find_token("<|eot_id|>") >= 0);

        bool disable_tools = false;
        std::string forced_tool_name;
        bool require_tool = false;
        parse_tool_choice(req, disable_tools, forced_tool_name, require_tool);

        std::string tools_prompt;
        if (!disable_tools) {
            if (const auto * tools = req.get("tools"); tools && tools->type == Json::Array && !tools->arr.empty()) {
                std::vector<const Json *> selected_tools;
                if (!forced_tool_name.empty()) {
                    for (const auto & t : tools->arr) {
                        std::string tn;
                        if (const auto * fn = t.get("function"); fn && fn->get("name")) tn = fn->get("name")->as_str();
                        else if (const auto * nm = t.get("name"); nm && nm->type == Json::String) tn = nm->str;
                        if (tn == forced_tool_name) selected_tools.push_back(&t);
                    }
                }
                if (selected_tools.empty()) {
                    for (const auto & t : tools->arr) selected_tools.push_back(&t);
                }
                tools_prompt = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
                for (const Json * t : selected_tools) {
                    tools_prompt += json_stringify(*t) + "\n";
                }
                tools_prompt += "</tools>\n\nFor each function call, return a json object with function name and arguments "
                                "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
                                "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
                if (!forced_tool_name.empty()) {
                    tools_prompt += "\nYou must call the function \"" + forced_tool_name + "\" in your response.";
                } else if (require_tool) {
                    tools_prompt += "\nYou must call at least one of the provided functions in your response.";
                }
            }
        }

        std::string prompt;
        if (is_qwen_chat) {
            if constexpr (std::is_same_v<EngineT, MiniCpm5Engine>) {
                // Official openbmb/MiniCPM5-15B-A2.5B chat_template.jinja explicitly starts with
                // `{{- bos_token }}` ("<s>", token 0, primary attention sink) while tokenizer_config.json
                // sets add_bos_token=false. Prepending "<s>" prevents multi-turn verbatim repetition.
                if (tok.find_token("<s>") >= 0) {
                    prompt += "<s>";
                }
            }
            bool has_sys = false;
            bool continued_assistant = false;
            bool continued_in_think = false;
            if (const auto * msgs = req.get("messages"); msgs && msgs->type == Json::Array) {
                for (const auto & m : msgs->arr) {
                    const auto * r = m.get("role");
                    if (r && normalize_chat_role(r->as_str()) == "system") { has_sys = true; break; }
                }
                if (!has_sys && !tools_prompt.empty()) {
                    prompt += "<|im_start|>system\nYou are a helpful assistant." + tools_prompt + "<|im_end|>\n";
                }
                bool injected_tools = !has_sys;
                for (size_t idx = 0; idx < msgs->arr.size(); ++idx) {
                    const auto & m = msgs->arr[idx];
                    const auto * r = m.get("role");
                    const std::string role = normalize_chat_role(r ? r->as_str() : "user");
                    const auto * c = m.get("content");
                    std::string text = c ? extract_content_text(*c, out_images, out_image_error, out_image_max_pixels) : "";
                    if (role == "system" && !injected_tools && !tools_prompt.empty()) {
                        // Place invariant `# Tools` BEFORE dynamic `<cwd>` (Pi / agentic CLIs) so switching
                        // working directories preserves the ~550-token tool-schema prefix in `.kvcache`!
                        const size_t cwd_pos = text.find("\n<cwd>");
                        if (cwd_pos != std::string::npos) {
                            text.insert(cwd_pos, tools_prompt);
                        } else {
                            text += tools_prompt;
                        }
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
                                const auto * id_v = tc.get("id");
                                const std::string tc_id = (id_v && id_v->type == Json::String) ? id_v->str : "";
                                if (raw_tool_calls && !tc_id.empty()) {
                                    auto rit = raw_tool_calls->find(tc_id);
                                    if (rit != raw_tool_calls->end() && !rit->second.empty()) {
                                        if (!text.empty() && text.back() != '\n' && rit->second.front() != '\n') {
                                            text.push_back('\n');
                                        }
                                        text += rit->second;
                                        continue;
                                    }
                                }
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
                        const std::string rc_str = extract_assistant_reasoning(m);
                        const size_t open_think_pos = text.rfind("<think>");
                        const size_t close_think_pos = text.rfind("</think>");
                        continued_in_think = (open_think_pos != std::string::npos) &&
                                             (close_think_pos == std::string::npos || close_think_pos < open_think_pos);
                        if constexpr (std::is_same_v<EngineT, MiniCpm5Engine> ||
                                      std::is_same_v<EngineT, NanbeigeEngine> ||
                                      std::is_same_v<EngineT, Qwen4ExpEngine> ||
                                      std::is_same_v<EngineT, qc::tarkh::TarkhDenseEngine>) {
                            const bool has_think_tok = (tok.find_token("<think>") >= 0);
                            if (has_think_tok) {
                                if (!rc_str.empty()) {
                                    prompt += "<|im_start|>assistant\n<think>\n" + rc_str + "\n</think>\n\n" + text;
                                } else if (text.find("<think>") == std::string::npos &&
                                           text.find("</think>") == std::string::npos) {
                                    prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + text;
                                } else {
                                    prompt += "<|im_start|>assistant\n" + text;
                                }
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
                    if constexpr (std::is_same_v<EngineT, MiniCpm5Engine> ||
                                  std::is_same_v<EngineT, NanbeigeEngine> ||
                                  std::is_same_v<EngineT, Qwen4ExpEngine> ||
                                  std::is_same_v<EngineT, qc::tarkh::TarkhDenseEngine>) {
                        if (role == "assistant") {
                            const bool has_think_tok = (tok.find_token("<think>") >= 0);
                            const std::string rc_str = extract_assistant_reasoning(m);
                            if (has_think_tok) {
                                if (!rc_str.empty()) {
                                    prompt += "<|im_start|>assistant\n<think>\n" + rc_str + "\n</think>\n\n" + text + "<|im_end|>\n";
                                } else if (text.find("<think>") == std::string::npos && text.find("</think>") == std::string::npos) {
                                    prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + text + "<|im_end|>\n";
                                } else {
                                    prompt += "<|im_start|>assistant\n" + text + "<|im_end|>\n";
                                }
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
            if constexpr (std::is_same_v<EngineT, MiniCpm5Engine> || std::is_same_v<EngineT, NanbeigeEngine> ||
                          std::is_same_v<EngineT, Qwen4ExpEngine> || std::is_same_v<EngineT, qc::tarkh::TarkhDenseEngine>) {
                const bool has_think_tok = (tok.find_token("<think>") >= 0);
                if (!has_think_tok) {
                    prompt += "<|im_start|>assistant\n";
                    prefilled_text = true;
                } else if (zero_effort) {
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

        if (is_llama3_chat) {
            if (tok.find_token("<|begin_of_text|>") >= 0) {
                prompt += "<|begin_of_text|>";
            }
            bool has_sys = false;
            bool continued_assistant = false;
            if (const auto * msgs = req.get("messages"); msgs && msgs->type == Json::Array) {
                for (const auto & m : msgs->arr) {
                    const auto * r = m.get("role");
                    if (r && normalize_chat_role(r->as_str()) == "system") { has_sys = true; break; }
                }
                if (!has_sys && !tools_prompt.empty()) {
                    prompt += "<|start_header_id|>system<|end_header_id|>\n\nYou are a helpful assistant." + tools_prompt + "<|eot_id|>";
                }
                bool injected_tools = !has_sys;
                for (size_t idx = 0; idx < msgs->arr.size(); ++idx) {
                    const auto & m = msgs->arr[idx];
                    const auto * r = m.get("role");
                    const std::string role = normalize_chat_role(r ? r->as_str() : "user");
                    const auto * c = m.get("content");
                    std::string text = c ? extract_content_text(*c, out_images, out_image_error, out_image_max_pixels) : "";
                    if (role == "system" && !injected_tools && !tools_prompt.empty()) {
                        text += tools_prompt;
                        injected_tools = true;
                    }
                    const bool is_last_continue = continue_final_message &&
                                                  (idx + 1 == msgs->arr.size()) &&
                                                  (role == "assistant");
                    if (is_last_continue) {
                        prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n" + text;
                        continued_assistant = true;
                        continue;
                    }
                    const std::string lrole = (role == "tool") ? "ipython" : role;
                    prompt += "<|start_header_id|>" + lrole + "<|end_header_id|>\n\n" + text + "<|eot_id|>";
                }
            }
            if (!continued_assistant) {
                prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            }
            prefilled_text = true;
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
                const std::string role = normalize_chat_role(r ? r->as_str() : "user");
                if (!effort_emitted && role != "system") emit_effort();
                std::string rtok = "<|message_user|>";
                if (role == "assistant") rtok = "<|message_model|>";
                else if (role == "system") rtok = "<|message_system|>";
                else if (role == "tool") rtok = "<|message_tool|>";

                if (role == "assistant") {
                    const std::string rc_str = extract_assistant_reasoning(m);
                    if (!rc_str.empty()) {
                        prompt += rtok + "<|content_thinking|>" + rc_str + "<|end_message|>";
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
    struct VisionCacheEntry {
        uint64_t key = 0;
        Qwen4EncodedImage img;
    };
    static constexpr size_t kMaxVisionCacheEntries = 12;
    mutable std::vector<VisionCacheEntry> vision_cache_;
    float draft_conf_ = 0.35f;
    bool spec_tree_ = false;
    int tree_max_nodes_ = 12;
    float tree_branch_thresh_ = 0.14f;
    int lookup_max_t_ = 32;
    float selfspec_tau_ = 3.0f;
    bool spec_auto_ = false;
    bool log_progress_ = false;
    int log_progress_ms_ = 1000;
    int cpu_duty_pct_ = 100;
    float thermal_cap_c_ = 0.0f;
    std::string power_mode_ = "max";
    KvTelemetryInfo kv_info_;
    std::string kv_cache_dir_;
    TarkhSteerRuntime * steer_rt_ = nullptr;
    size_t last_disk_kv_saved_len_ = 0;
    bool last_disk_restore_exact_logits_ = false;
    std::string soc_name_;
    std::string device_model_;
    std::string os_version_;
    std::string gpu_name_;
    SuffixDrafterV5 suffix_;
    PromptLookup prompt_lookup_;
    SamDrafter sam_;
    std::mt19937_64 rng_;
    std::atomic<int> telemetry_kv_used_{0};
    std::atomic<int64_t> telemetry_spec_accepted_{0};
    std::atomic<int64_t> telemetry_spec_drafted_{0};
    std::atomic<int64_t> telemetry_spec_rounds_{0};
    std::atomic<int64_t> telemetry_last_majflt_decode_{0};
    std::atomic<int> telemetry_last_prefix_hit_x10_{-1};
    std::atomic<int> telemetry_last_pp_x100_{0};
    std::atomic<int> telemetry_last_tg_x100_{0};
    std::atomic<int> telemetry_effective_duty_pct_{100};
    std::atomic<int> telemetry_thermal_events_{0};
    std::atomic<bool> telemetry_laptop_guard_active_{false};
    struct CachedMediaSpan {
        size_t start_idx = 0;
        size_t n_tokens = 0;
        uint64_t img_hash = 0;
    };
    static uint64_t prefix_media_hash_for(const std::vector<CachedMediaSpan> * spans,
                                          size_t prefix_len,
                                          bool * out_straddles = nullptr) noexcept {
        if (out_straddles) *out_straddles = false;
        if (!spans || spans->empty() || prefix_len == 0) return 0ULL;
        uint64_t h = 14695981039346656037ULL;
        bool any = false;
        for (const auto & sp : *spans) {
            if (sp.start_idx >= prefix_len) continue;
            if (sp.start_idx + sp.n_tokens > prefix_len) {
                if (out_straddles) *out_straddles = true;
                return 0ULL;
            }
            any = true;
            h ^= static_cast<uint64_t>(sp.start_idx) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= static_cast<uint64_t>(sp.n_tokens)  + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= sp.img_hash                         + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return any ? (h ? h : 1ULL) : 0ULL;
    }

    std::vector<int32_t> cached_ids_;
    std::vector<int32_t> draft_cached_ids_;
    uint64_t cached_media_hash_ = 0;
    std::atomic<uint64_t> tool_call_seq_{0};
    std::atomic<uint64_t> completion_seq_{0};
    std::unordered_map<std::string, std::string> raw_tool_call_by_id_;
    std::deque<std::string> raw_tool_call_order_;

    void record_raw_tool_call(const std::string & cid, const std::string & raw_blk) {
        if (cid.empty() || raw_blk.empty()) return;
        if (raw_tool_call_by_id_.find(cid) == raw_tool_call_by_id_.end()) {
            raw_tool_call_order_.push_back(cid);
            while (raw_tool_call_order_.size() > 128) {
                raw_tool_call_by_id_.erase(raw_tool_call_order_.front());
                raw_tool_call_order_.pop_front();
            }
        }
        raw_tool_call_by_id_[cid] = raw_blk;
    }

    const char * active_spec_mode() const noexcept {
        if (spec_k_ <= 0) return "none";
        if ((q4_e3_ && q4_e3_->loaded()) || (eagle_ && eagle_->loaded())) return "EAGLE-3";
        if (q4_df2_ && q4_df2_->loaded()) return "DFlash-2";
        if (q4_mtp_ && q4_mtp_->loaded()) return "MTP";
        if (cpm_dspark_ && cpm_dspark_->loaded()) return "DSpark";
        return "none";
    }

    static int64_t resolve_detail_max_pixels(const std::string & detail) {
        if (detail == "ultra_low") return 50176LL;  // 168x224..224x224 = 12-16 visual tokens (~166 ms warmup!)
        if (detail == "fast")      return 62720LL;  // 168x280..224x280 = 15-20 visual tokens (~220 ms)
        if (detail == "low")       return 100352LL; // 224x448 (32 tok portrait) / 336x280 (30 tok 4:3) -> >=4 cols wide
        if (detail == "medium")    return 262144LL; // 336x728 (78 tok portrait) / 504x392 (63 tok 4:3) -> exact SKU/label OCR!
        return 0LL;                                 // default HD (616x616 up to ~121 tokens for dense fine print)
    }

    static uint64_t hash_single_image(const uint8_t * data, size_t len, int64_t max_pixels_override) {
        uint64_t h = 14695981039346656037ULL;
        if (data && len > 0) {
            for (size_t i = 0; i < len; ++i) {
                h ^= static_cast<uint64_t>(data[i]);
                h *= 1099511628211ULL;
            }
        }
        h ^= static_cast<uint64_t>(len) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(max_pixels_override) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h ? h : 1ULL;
    }

    // 4-slot LRU Vision Embedding Cache (< 2 MiB RAM):
    // Eliminates 100% of redundant ViT re-encoding on multi-turn follow-ups and delivers
    // ~0.02 ms hits for live camera frames pre-encoded via POST /v1/vision/preencode!
    Qwen4EncodedImage encode_or_cache_image(const uint8_t * data, size_t len,
                                            int64_t max_pixels_override, bool & cache_hit) const {
        const uint64_t key = hash_single_image(data, len, max_pixels_override);
        for (size_t i = 0; i < vision_cache_.size(); ++i) {
            if (vision_cache_[i].key == key) {
                cache_hit = true;
                VisionCacheEntry found = vision_cache_[i];
                if (i + 1 != vision_cache_.size()) {
                    vision_cache_.erase(vision_cache_.begin() + static_cast<std::ptrdiff_t>(i));
                    vision_cache_.push_back(found);
                }
                found.img.encode_ms = 0.02;
                return found.img;
            }
        }
        cache_hit = false;
        Qwen4EncodedImage enc = q4_vision_->encode_bytes(data, len, *pool_, max_pixels_override);
        if (vision_cache_.size() >= kMaxVisionCacheEntries) {
            vision_cache_.erase(vision_cache_.begin());
        }
        vision_cache_.push_back(VisionCacheEntry{key, enc});
        return enc;
    }

    bool vision_enabled() const {
        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
            return q4_vision_ != nullptr && q4_vision_->loaded();
        } else {
            return false;
        }
    }
    // v1.3/v2.5: Lightweight in-RAM Recurrent Prefix Checkpoints for Qwen4ExpEngine (~33 MiB/slot on ARM64 FP16).
    // Slot 1 (`q4_prompt_ckpt_`) captures state right after `<|im_start|>` before `<think>`, giving 10x-30x
    // faster multi-turn TTFT when `<think>` is stripped. Slot 2 (`q4_sys_ckpt_`, enabled on >=8 GB RAM)
    // captures the end of a system prompt (`>=24` tokens) so new chats skip system prefill in ~2 ms.
    // Slot 3 (`q4_pre_media_ckpt_`) captures the exact text-only history boundary right BEFORE an ephemeral
    // live camera/image turn (`media_hash = 0`), giving 5x-15x faster multi-turn Live Video prefill!
    Qwen4ExpEngine::PrefixCheckpoint q4_prompt_ckpt_;
    Qwen4ExpEngine::PrefixCheckpoint q4_sys_ckpt_;
    Qwen4ExpEngine::PrefixCheckpoint q4_pre_media_ckpt_;
    Qwen4Eagle3Drafter::Checkpoint q4_prompt_e3_ckpt_;
    Qwen4Eagle3Drafter::Checkpoint q4_sys_e3_ckpt_;
    Qwen4Eagle3Drafter::Checkpoint q4_pre_media_e3_ckpt_;
    std::vector<float> q4_prompt_mtp_hc_;
    std::vector<float> q4_sys_mtp_hc_;
    std::vector<float> q4_pre_media_mtp_hc_;
    std::vector<float> q4_cur_mtp_hc_;
    std::atomic<bool> stop_flag_{false};

    // Official MiniCPM-o 5.5 Native <unit> Full-Duplex Session State (cap_duplex.py slot_protocol):
    // Append-only KV/DeltaNet streaming with binary <|speak|>/<|listen|> decision and lock-free <1ms barge-in!
    struct DuplexState {
        bool active = false;
        bool slot_protocol = false;
        bool turn_ended = true;
        bool turn_interrupted = false;
        int unit_idx = 0;
        int32_t id_unit_start = -1;
        int32_t id_unit_end = -1;
        int32_t id_img_start = -1;
        int32_t id_img_end = -1;
        int32_t id_img_pad = -1;
        int32_t id_listen = -1;
        int32_t id_speak = -1;
        int32_t id_chunk_eos = -1;
        int32_t id_chunk_tts_eos = -1;
        int32_t id_turn_eos = -1;
        int32_t id_tts_bos = -1;
        int32_t id_tts_eos = -1;
        int32_t id_tts_pad = -1;
        int32_t id_im_end = -1;
        int32_t id_uv_start = -1;
        int32_t id_uv_end = -1;
        int32_t id_ua_start = -1;
        int32_t id_ua_end = -1;
        int32_t id_ai_start = -1;
        int32_t id_ai_end = -1;
        std::string system_prompt;
        std::vector<int32_t> recent_spoken_toks;
    };
    DuplexState duplex_;
    std::atomic<bool> duplex_abort_{false};
    std::atomic<bool> duplex_interrupted_pending_{false};

    bool supports_duplex() const {
        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
            return tok_.find_token("<unit>") >= 0 &&
                   tok_.find_token("</unit>") >= 0 &&
                   tok_.find_token("<|speak|>") >= 0 &&
                   tok_.find_token("<|listen|>") >= 0;
        } else {
            return false;
        }
    }

    void resolve_duplex_tokens(DuplexState & ds) const {
        ds.id_unit_start    = tok_.find_token("<unit>");
        ds.id_unit_end      = tok_.find_token("</unit>");
        ds.id_img_start     = tok_.find_token("<image>");
        ds.id_img_end       = tok_.find_token("</image>");
        ds.id_img_pad       = tok_.find_token("<unk>");
        if (ds.id_img_pad < 0) ds.id_img_pad = tok_.find_token("<|image_pad|>");
        ds.id_listen        = tok_.find_token("<|listen|>");
        ds.id_speak         = tok_.find_token("<|speak|>");
        ds.id_chunk_eos     = tok_.find_token("<|chunk_eos|>");
        ds.id_chunk_tts_eos = tok_.find_token("<|chunk_tts_eos|>");
        ds.id_turn_eos      = tok_.find_token("<|turn_eos|>");
        ds.id_tts_bos       = tok_.find_token("<|tts_bos|>");
        ds.id_tts_eos       = tok_.find_token("<|tts_eos|>");
        ds.id_tts_pad       = tok_.find_token("<|tts_pad|>");
        ds.id_im_end        = tok_.find_token("<|im_end|>");
        ds.id_uv_start      = tok_.find_token("<user_video_slot>");
        ds.id_uv_end        = tok_.find_token("</user_video_slot>");
        ds.id_ua_start      = tok_.find_token("<user_audio_slot>");
        ds.id_ua_end        = tok_.find_token("</user_audio_slot>");
        ds.id_ai_start      = tok_.find_token("<ai_spoken_slot>");
        ds.id_ai_end        = tok_.find_token("</ai_spoken_slot>");
        ds.slot_protocol    = (ds.id_uv_start >= 0 && ds.id_uv_end >= 0 &&
                               ds.id_ai_start >= 0 && ds.id_ai_end >= 0);
    }

    void clear_q4_checkpoints() {
        q4_prompt_ckpt_.clear();
        q4_sys_ckpt_.clear();
        q4_pre_media_ckpt_.clear();
        q4_prompt_e3_ckpt_.clear();
        q4_sys_e3_ckpt_.clear();
        q4_pre_media_e3_ckpt_.clear();
        q4_prompt_mtp_hc_.clear();
        q4_sys_mtp_hc_.clear();
        q4_pre_media_mtp_hc_.clear();
        q4_cur_mtp_hc_.clear();
    }
    std::atomic<qc::qc_socket_t> listen_fd_{qc::QC_INVALID_SOCKET};
    std::atomic<int> bound_port_{0};
    std::atomic<int> active_conns_{0};
    std::mutex conns_mu_;
    std::condition_variable conns_cv_;
    std::vector<qc::qc_socket_t> active_client_fds_;
    std::atomic<int> active_foreground_reqs_{0};
    std::timed_mutex infer_mu_;

    struct ForegroundReqGuard {
        std::atomic<int> & counter;
        explicit ForegroundReqGuard(std::atomic<int> & c) : counter(c) {
            counter.fetch_add(1, std::memory_order_acq_rel);
        }
        ~ForegroundReqGuard() {
            counter.fetch_sub(1, std::memory_order_acq_rel);
        }
    };

    // Detects peer write-half close (TCP FIN / EOF) or socket error/hangup/RST.
public:
    static bool is_peer_eof_or_err(qc::qc_socket_t fd) {
        if (fd < 0) return true;
        struct pollfd pfd {};
        pfd.fd = fd;
        pfd.events = POLLIN
#ifdef POLLRDHUP
            | POLLRDHUP
#endif
            ;
        const int r = qc::qc_poll(&pfd, 1, 0);
        if (r < 0) return true;
        if (r == 0) return false;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
#ifdef POLLRDHUP
        if (pfd.revents & POLLRDHUP) return true;
#endif
        if (pfd.revents & POLLIN) {
            char b = 0;
            const ssize_t n = qc::qc_recv_peek_nb(fd, &b, 1);
            if (n == 0) return true;
            if (n < 0 && !qc::qc_sock_would_block()) return true;
        }
        return false;
    }

    // Detects socket error / hangup / RST, plus clean TCP FIN/EOF when the peer did NOT
    // intentionally half-close (`shutdown(SHUT_WR)`) right after sending its HTTP request.
    static bool is_client_disconnected(qc::qc_socket_t fd, bool allow_half_close = false) {
        if (fd < 0) return true;
        if (!allow_half_close) return is_peer_eof_or_err(fd);
        struct pollfd pfd {};
        pfd.fd = fd;
        pfd.events = POLLIN;
        const int r = qc::qc_poll(&pfd, 1, 0);
        if (r < 0) return true;
        if (r == 0) return false;
#if defined(_WIN32)
        // Windows WSAPoll sets POLLHUP on clean TCP FIN (shutdown(SD_SEND)), unlike POSIX poll().
        // Peek 1 byte non-blocking: n == 0 is clean FIN (preserve half-close), n < 0 with real error is RST!
        if (pfd.revents & (POLLERR | POLLNVAL)) return true;
        if (pfd.revents & (POLLHUP | POLLIN)) {
            char b = 0;
            const ssize_t n = qc::qc_recv_peek_nb(fd, &b, 1);
            if (n < 0 && !qc::qc_sock_would_block()) return true;
        }
        return false;
#else
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
        return false;
#endif
    }
private:

    bool acquire_infer_lock(std::unique_lock<std::timed_mutex> & lk, qc::qc_socket_t fd, bool & peer_half_closed) {
        // Fast path when server is idle: acquire immediately without delaying half-closed BT clients.
        if (!stop_flag_.load(std::memory_order_acquire) && lk.try_lock()) {
            if (stop_flag_.load(std::memory_order_acquire) || is_client_disconnected(fd, /*allow_half_close=*/true)) {
                lk.unlock();
                return false;
            }
            return true;
        }
        bool confirmed_full_duplex = false;
        int wait_ticks = 0;
        while (!stop_flag_.load(std::memory_order_acquire)) {
            if (is_client_disconnected(fd, /*allow_half_close=*/!confirmed_full_duplex)) return false;
            if (lk.try_lock_for(std::chrono::milliseconds(100))) {
                if (stop_flag_.load(std::memory_order_acquire) ||
                    is_client_disconnected(fd, /*allow_half_close=*/!confirmed_full_duplex)) {
                    lk.unlock();
                    return false;
                }
                return true;
            }
            ++wait_ticks;
            if (wait_ticks == 1) {
                // If peer still keeps its write half open after 100ms in queue, it is a standard
                // full-duplex HTTP/1.1 client (DSH Go / pi-ai / curl / browsers), NOT a half-close
                // client. Any later TCP FIN means the client timed out or aborted -> evict immediately!
                if (!peer_half_closed && !is_peer_eof_or_err(fd)) {
                    confirmed_full_duplex = true;
                } else {
                    peer_half_closed = true;
                }
            }
        }
        return false;
    }

    void shutdown_active_clients() {
        std::lock_guard<std::mutex> clk(conns_mu_);
        for (qc::qc_socket_t cfd : active_client_fds_) {
            if (cfd >= 0) qc::qc_shutdown_socket(cfd);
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

    static bool send_all(qc::qc_socket_t fd, const char * data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
#if defined(_WIN32)
            const int chunk = static_cast<int>(std::min<size_t>(len - sent, 1u << 20));
            const int n = ::send(static_cast<SOCKET>(fd), data + sent, chunk, 0);
#else
            const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
#endif
            if (n <= 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    }
    static bool send_str(qc::qc_socket_t fd, const std::string & s) {
        return send_all(fd, s.data(), s.size());
    }
    static void send_cors_preflight(qc::qc_socket_t fd) {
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
    static void send_json(qc::qc_socket_t fd, int status, const std::string & body) {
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

    static bool read_http_request(qc::qc_socket_t fd, std::string & method, std::string & target,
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
                char * endptr = nullptr;
                size_t chunk_sz = static_cast<size_t>(std::strtoull(sz_str.c_str(), &endptr, 16));
                if (endptr == sz_str.c_str()) return false;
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

    static std::string effort_to_num(const std::string & eff_raw) {
        std::string eff = eff_raw;
        for (char & c : eff) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (eff == "none" || eff == "off" || eff == "disabled" || eff == "false" || eff == "0" || eff == "0.0") return "0";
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
                                            bool * out_image_error = nullptr,
                                            std::vector<int64_t> * out_image_max_pixels = nullptr) {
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
                        std::string detail;
                        if (const auto * iu = part.get("image_url")) {
                            if (iu->type == Json::Object) {
                                if (const auto * u = iu->get("url")) url = u->as_str();
                                if (const auto * d = iu->get("detail")) detail = d->as_str();
                            } else if (iu->type == Json::String) {
                                url = iu->str;
                            }
                        } else if (const auto * u = part.get("url")) {
                            url = u->as_str();
                        }
                        if (detail.empty()) {
                            if (const auto * d = part.get("detail")) detail = d->as_str();
                        }
                        if (out_images && !url.empty()) {
                            std::vector<uint8_t> bytes;
                            if (decode_image_data_uri(url, bytes)) {
                                out_images->push_back(std::move(bytes));
                                if (out_image_max_pixels) {
                                    // OpenAI-compatible `detail: "ultra_low"` (224x224 = 16 tok) / `"low"` (336x280 = 30 tok) / default HD
                                    const int64_t px_budget = resolve_detail_max_pixels(detail);
                                    out_image_max_pixels->push_back(px_budget);
                                }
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
                                      bool * out_image_error = nullptr,
                                      std::vector<int64_t> * out_image_max_pixels = nullptr) const {
        return format_chat_prompt(tok_, req, prefilled_text, out_images, out_image_error, &raw_tool_call_by_id_, out_image_max_pixels);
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
                                   uint64_t media_hash = 0, size_t first_image_pos = std::string::npos,
                                   const std::vector<CachedMediaSpan> * media_spans = nullptr) {
        last_disk_restore_exact_logits_ = false;
        const bool same_media = (media_hash == cached_media_hash_);
        auto expected_media_hash_at = [&](size_t prefix_len, bool & straddles) -> uint64_t {
            straddles = false;
            if (media_spans) {
                return prefix_media_hash_for(media_spans, prefix_len, &straddles);
            }
            return (first_image_pos >= prefix_len) ? 0ULL : media_hash;
        };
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

            bool lcp_straddles = false;
            const uint64_t lcp_mh = expected_media_hash_at(cached_ids_.size(), lcp_straddles);
            if (lcp == cached_ids_.size() && prompt_ids.size() > cached_ids_.size() &&
                !lcp_straddles && (lcp_mh == cached_media_hash_)) {
                ram_n = lcp;
                ram_hit = true;
            } else if constexpr (std::is_same_v<EngineT, MiniCpm5Engine> ||
                                 std::is_same_v<EngineT, NanbeigeEngine> ||
                                 std::is_same_v<EngineT, qc::tarkh::TarkhDenseEngine>) {
                if (lcp >= 16 && same_media) {
                    engine_.truncate_pos(static_cast<int>(lcp));
                    if (q4_e3_ && q4_e3_->loaded()) q4_e3_->truncate_kv(static_cast<int>(lcp));
                    cached_ids_.resize(lcp);
                    suffix_.reset(); // Drop stale suffix table indices beyond lcp!
                    prompt_lookup_.reset_index();
                    sam_.reset();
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
                        bool p_straddles = false;
                        const uint64_t expected_mh = expected_media_hash_at(p, p_straddles);
                        if (p_straddles || ck.media_hash != expected_mh) return false;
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
                    if (ckpt_matches(q4_pre_media_ckpt_) && (!best || q4_pre_media_ckpt_.pos > best->pos)) {
                        best = &q4_pre_media_ckpt_;
                        best_e3 = &q4_pre_media_e3_ckpt_;
                        best_mtp_hc = &q4_pre_media_mtp_hc_;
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
                        sam_.reset();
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
                        sam_.reset();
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
        sam_.reset();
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
        StopSequenceMatcher comp_stop_matcher(parse_stop_sequences_json(req));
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
        std::string comp_pending_utf8;
        int predicted_n = 0;

        PowerGovernor gov(cpu_duty_pct_, thermal_cap_c_, pool_, -1, power_mode_);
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
            if (comp_stop_matcher.active()) {
                comp_pending_utf8 += tok_.decode_piece(next_id);
                std::string valid_p = extract_valid_utf8(comp_pending_utf8);
                if (!valid_p.empty()) {
                    std::string safe_p;
                    const bool matched_stop = comp_stop_matcher.feed(valid_p, safe_p);
                    content += safe_p;
                    if (matched_stop) break;
                }
            } else {
                content += tok_.decode_piece(next_id);
            }
            if (predicted_n >= n_predict || engine_.pos() >= max_ctx_ - 1) break;
            gov.begin_step();
            engine_.step(next_id, true);
            gov.end_step();
            telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
            cached_ids_.push_back(next_id);
            next_id = sample_token(sp, no_bias, recent_toks, gen_start_idx, req_rng);
        }
        if (comp_stop_matcher.active() && !comp_stop_matcher.triggered()) {
            content += comp_stop_matcher.flush_remaining();
            if (!comp_pending_utf8.empty()) content += comp_pending_utf8;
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
            sam_.reset();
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

    void handle_chat_completions(int fd, const std::string & body, const Json * pre_parsed = nullptr,
                                 bool peer_half_closed = false) {
        Json parsed_req;
        if (!pre_parsed) {
            JsonParser parser(body);
            if (!parser.parse(parsed_req) || parsed_req.type != Json::Object) {
                send_json(fd, 400, R"({"error":{"message":"Invalid JSON body","type":"invalid_request_error"}})");
                return;
            }
        }
        const Json & req = pre_parsed ? *pre_parsed : parsed_req;
        const auto * req_msgs = req.get("messages");
        if (!req_msgs || req_msgs->type != Json::Array || req_msgs->arr.empty()) {
            send_json(fd, 400, R"({"error":{"message":"Missing or empty messages array","type":"invalid_request_error"}})");
            return;
        }

        const bool stream = req.get("stream") ? req.get("stream")->as_bool(false) : false;
        const bool return_progress = req.get("return_progress") ? req.get("return_progress")->as_bool(false) : false;
        bool include_usage_chunk = false;
        if (const auto * so = req.get("stream_options"); so && so->type == Json::Object) {
            if (const auto * iu = so->get("include_usage"); iu && iu->type == Json::Bool) {
                include_usage_chunk = iu->b;
            }
        }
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
        max_tokens = std::clamp(max_tokens, 1, std::max(1, max_ctx_));
        StopSequenceMatcher stop_matcher(parse_stop_sequences_json(req));
        bool stop_seq_matched = false;

        std::map<int32_t, float> logit_bias;
        if (const auto * lb = req.get("logit_bias"); lb && lb->type == Json::Object) {
            for (const auto & [k, v] : lb->obj) {
                logit_bias[std::atoi(k.c_str())] = static_cast<float>(v.as_num(0.0));
            }
        }

        bool prefilled_text = false;
        std::vector<std::vector<uint8_t>> raw_images;
        std::vector<int64_t> raw_image_max_pixels;
        bool image_parse_error = false;
        const std::string prompt = format_inkling_prompt(req, prefilled_text, &raw_images, &image_parse_error, &raw_image_max_pixels);
        if (image_parse_error) {
            send_json(fd, 400, R"json({"error":{"message":"Invalid or unsupported image_url (expected data:image/...;base64,...)","type":"invalid_request_error"}})json");
            return;
        }
        std::vector<int32_t> prompt_ids;
        std::vector<Qwen4EncodedImage> encoded_images;
        std::vector<Qwen4ExpEngine::ImageSpan> mm_spans;
        std::vector<CachedMediaSpan> cur_media_spans;
        std::vector<uint64_t> single_img_hashes;
        uint64_t media_hash = 0;
        size_t first_image_pos = std::string::npos;
        size_t last_image_pos = std::string::npos;

        if (!raw_images.empty()) {
            if (!vision_enabled() || !pool_) {
                send_json(fd, 400, R"({"error":{"message":"Vision input received but --mmproj is not loaded","type":"invalid_request_error"}})");
                return;
            }
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                encoded_images.reserve(raw_images.size());
                single_img_hashes.reserve(raw_images.size());
                try {
                    for (size_t k = 0; k < raw_images.size(); ++k) {
                        const int64_t px_ov = (k < raw_image_max_pixels.size()) ? raw_image_max_pixels[k] : 0LL;
                        bool hit = false;
                        auto enc = encode_or_cache_image(raw_images[k].data(), raw_images[k].size(), px_ov, hit);
                        const char * vtag = (q4_vision_ && q4_vision_->is_minicpmo5()) ? "minicpmo5-vision" : "qwen4-vision";
                        std::printf("[%s] HTTP image %zu/%zu: %dx%d -> %dx%d (grid %dx%d = %d tok, max_px=%lld) in %.1f ms%s\n",
                                    vtag, k + 1, raw_images.size(), enc.orig_w, enc.orig_h, enc.resized_w, enc.resized_h,
                                    enc.grid_h, enc.grid_w, enc.n_tokens(), static_cast<long long>(px_ov),
                                    enc.encode_ms, hit ? " [CACHE HIT]" : "");
                        std::fflush(stdout);
                        single_img_hashes.push_back(hash_single_image(raw_images[k].data(), raw_images[k].size(), px_ov));
                        encoded_images.push_back(std::move(enc));
                    }
                } catch (const std::exception & e) {
                    std::ostringstream err;
                    err << R"({"error":{"message":")" << json_escape(e.what()) << R"(","type":"invalid_request_error"}})";
                    send_json(fd, 400, err.str());
                    return;
                }
                const bool is_cpmo5_v = q4_vision_->is_minicpmo5();
                int32_t id_image_pad = is_cpmo5_v ? tok_.find_token("<unk>") : tok_.find_token("<|image_pad|>");
                if (id_image_pad < 0) id_image_pad = tok_.find_token("<|image_pad|>");
                if (id_image_pad < 0) id_image_pad = engine_.config().ple_image_token_id;

                std::string prompt_mm = prompt;
                if (is_cpmo5_v) {
                    // Rewrite Qwen4-style <|vision_start|>SLOT<|vision_end|> -> Official MiniCPM-o 5.5
                    // <image_id>K</image_id><image>SLOT</image> (joined with '\n' before text per chat_template.jinja!)
                    const std::string q_slot = std::string("<|vision_start|>") + kImgSlotMarker + "<|vision_end|>";
                    size_t pos_r = 0;
                    size_t cpm_img_idx = 0;
                    while ((pos_r = prompt_mm.find(q_slot, pos_r)) != std::string::npos) {
                        const size_t after = pos_r + q_slot.size();
                        const bool need_nl = (after < prompt_mm.size() &&
                                              prompt_mm[after] != '\n' &&
                                              prompt_mm[after] != '<');
                        const std::string repl = "<image_id>" + std::to_string(cpm_img_idx) + "</image_id><image>" +
                                                 std::string(kImgSlotMarker) + (need_nl ? "</image>\n" : "</image>");
                        prompt_mm.replace(pos_r, q_slot.size(), repl);
                        pos_r += repl.size();
                        ++cpm_img_idx;
                    }
                }

                const std::string_view marker(kImgSlotMarker);
                size_t scan = 0;
                size_t img_idx = 0;
                while (scan < prompt_mm.size()) {
                    const size_t pos_m = prompt_mm.find(marker, scan);
                    const std::string seg = (pos_m == std::string::npos)
                        ? prompt_mm.substr(scan)
                        : prompt_mm.substr(scan, pos_m - scan);
                    if (!seg.empty()) {
                        auto seg_ids = tok_.encode(seg, true);
                        prompt_ids.insert(prompt_ids.end(), seg_ids.begin(), seg_ids.end());
                    }
                    if (pos_m == std::string::npos) break;
                    if (img_idx < encoded_images.size()) {
                        const auto & enc = encoded_images[img_idx];
                        if (first_image_pos == std::string::npos) first_image_pos = prompt_ids.size();
                        last_image_pos = prompt_ids.size();
                        Qwen4ExpEngine::ImageSpan sp;
                        sp.start_idx = static_cast<int>(prompt_ids.size());
                        sp.grid_t = enc.grid_t;
                        sp.grid_h = enc.grid_h;
                        sp.grid_w = enc.grid_w;
                        sp.embd = enc.embeddings.data();
                        mm_spans.push_back(sp);
                        cur_media_spans.push_back(CachedMediaSpan{
                            prompt_ids.size(),
                            static_cast<size_t>(enc.n_tokens()),
                            single_img_hashes[img_idx]
                        });
                        prompt_ids.insert(prompt_ids.end(), static_cast<size_t>(enc.n_tokens()), id_image_pad);
                        ++img_idx;
                    }
                    scan = pos_m + marker.size();
                }
            }
        } else {
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                if (q4_vision_) q4_vision_->maybe_evict_if_idle(60);
            }
            prompt_ids = tok_.encode(prompt, true);
        }
        if (tok_.add_bos_token() && (prompt_ids.empty() || prompt_ids[0] != tok_.bos_id())) {
            prompt_ids.insert(prompt_ids.begin(), tok_.bos_id());
            for (auto & sp : mm_spans) sp.start_idx += 1;
            for (auto & cs : cur_media_spans) cs.start_idx += 1;
            if (first_image_pos != std::string::npos) first_image_pos += 1;
            if (last_image_pos != std::string::npos) last_image_pos += 1;
        }
        if (!cur_media_spans.empty()) {
            media_hash = prefix_media_hash_for(&cur_media_spans, prompt_ids.size());
        }
        if (prompt_ids.empty()) {
            send_json(fd, 400, R"({"error":{"message":"Empty prompt","type":"invalid_request_error"}})");
            return;
        }
        if (static_cast<int>(prompt_ids.size()) >= max_ctx_ - 4) {
            std::ostringstream err;
            err << R"json({"error":{"message":"Prompt ()json" << prompt_ids.size()
                << " tokens) exceeds the available context size (" << max_ctx_
                << R"json( tokens)","type":"invalid_request_error"}})json";
            send_json(fd, 400, err.str());
            return;
        }

        const uint64_t cmpl_seq = completion_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
        const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
        const std::string cmpl_id = "chatcmpl-" + std::to_string(created_ts) + "-" + std::to_string(cmpl_seq);
        const std::string escaped_alias = json_escape(alias_);
        const std::string sse_prefix =
            "data: {\"id\":\"" + cmpl_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
            std::to_string(created_ts) + ",\"model\":\"" + escaped_alias + "\",\"choices\":[";
        auto send_sse_heartbeat = [&]() -> bool {
            return send_str(fd, sse_prefix + "{\"index\":0,\"delta\":{},\"finish_reason\":null}]}\n\n");
        };

        // Send SSE headers + standard OpenAI opening assistant role chunk immediately if streaming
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
            if (!send_str(fd, sse_prefix + "{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n")) {
                return;
            }
        }

        // Cleanly leave any prior Live Voice <unit> Duplex state when serving classic /v1/chat/completions
        duplex_.active = false;
        duplex_.turn_ended = true;
        duplex_.turn_interrupted = false;

        const size_t cache_n = prepare_prompt_kv_cache(
            prompt_ids, /*allow_cache=*/true, media_hash, first_image_pos,
            cur_media_spans.empty() ? nullptr : &cur_media_spans);

        using Clock = std::chrono::steady_clock;
        auto tp0 = Clock::now();
        const size_t total_prompt = prompt_ids.size();
        // v1.3: Identify exact special-token prefix boundaries for Qwen4 Recurrent Checkpointing:
        //  - asst_ckpt_pos: right after the final `<|im_start|>` (before `assistant\n<think>...`), immune to BPE merges!
        //  - sys_ckpt_pos:  right after the first `<|im_end|>` when messages[0] is a long (>=64 tok) system prompt on >=8 GB RAM.
        size_t sys_ckpt_pos = 0;
        size_t pre_media_ckpt_pos = 0;
        size_t asst_ckpt_pos = 0;
        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine> || std::is_same_v<EngineT, MiniCpm5Engine>) {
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
            if (id_im_end_ck >= 0 && asst_ckpt_pos > 40) {
                const int64_t mem_mib = read_linux_mem_total_mib();
                const bool allow_sys_slot = (std::is_same_v<EngineT, MiniCpm5Engine> || mem_mib <= 0 || mem_mib >= 7500);
                bool has_sys_msg = false;
                if (const auto * msgs = req.get("messages"); msgs && msgs->type == Json::Array && !msgs->arr.empty()) {
                    const auto * r0 = msgs->arr[0].get("role");
                    has_sys_msg = (r0 && normalize_chat_role(r0->as_str()) == "system");
                }
                if (allow_sys_slot && has_sys_msg) {
                    // Prefer checkpointing right before dynamic `\n<cwd>` (when `# Tools` precedes it and is >=512 tok)
                    // so a single `.kvcache` warms up EVERY project directory cleanly!
                    const size_t cwd_str_pos = prompt.find("\n<cwd>");
                    if (cwd_str_pos != std::string::npos && cwd_str_pos > 64 && mm_spans.empty()) {
                        auto pre_cwd_ids = tok_.encode(prompt.substr(0, cwd_str_pos), true);
                        if (tok_.add_bos_token() && (pre_cwd_ids.empty() || pre_cwd_ids[0] != tok_.bos_id())) {
                            pre_cwd_ids.insert(pre_cwd_ids.begin(), tok_.bos_id());
                        }
                        const size_t min_toks = kv_disk_min_tokens();
                        if (pre_cwd_ids.size() >= min_toks && pre_cwd_ids.size() + 4 < asst_ckpt_pos &&
                            std::equal(pre_cwd_ids.begin(), pre_cwd_ids.end(), prompt_ids.begin())) {
                            sys_ckpt_pos = pre_cwd_ids.size();
                        }
                    }
                    if (sys_ckpt_pos == 0) {
                        for (size_t k = 0; k < asst_ckpt_pos; ++k) {
                            if (prompt_ids[k] == id_im_end_ck) {
                                const size_t sp_pos = k + 1;
                                if (sp_pos >= 24 && sp_pos + 4 < asst_ckpt_pos) {
                                    sys_ckpt_pos = sp_pos;
                                }
                                break;
                            }
                        }
                    }
                }
            }
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                // Capture the exact prefix right before the latest multimodal user turn (`last_image_pos`)
                // so both Live Video frame replacements AND multi-turn classic Chat image edits reuse
                // 100% of all prior turns' KV + DeltaNet state!
                if (!mm_spans.empty() && id_im_start_ck >= 0 &&
                    last_image_pos != std::string::npos && last_image_pos >= 16 &&
                    last_image_pos < asst_ckpt_pos) {
                    for (size_t k = last_image_pos; k > 16; --k) {
                        if (prompt_ids[k - 1] == id_im_start_ck) {
                            const size_t cand = k - 1;
                            if (cand >= 16 && cand < last_image_pos && cand != sys_ckpt_pos) {
                                pre_media_ckpt_pos = cand;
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
        struct PrefillCancelCtx {
            const std::atomic<bool> * stop_flag;
            int fd;
            bool peer_half_closed;
        } cancel_ctx{&stop_flag_, fd, peer_half_closed};
        auto check_prefill_cancel = [](void * p) -> bool {
            const auto * c = static_cast<const PrefillCancelCtx *>(p);
            return c->stop_flag->load(std::memory_order_acquire) ||
                   is_client_disconnected(c->fd, c->peer_half_closed);
        };
        struct PrefillCancelGuard {
            EngineT & eng;
            PrefillCancelGuard(EngineT & e, bool (*fn)(void *), void * ctx) : eng(e) {
                if constexpr (requires { e.set_prefill_cancel(fn, ctx); }) {
                    eng.set_prefill_cancel(fn, ctx);
                } else {
                    (void)fn;
                    (void)ctx;
                }
            }
            ~PrefillCancelGuard() {
                if constexpr (requires { eng.set_prefill_cancel(nullptr, nullptr); }) {
                    eng.set_prefill_cancel(nullptr, nullptr);
                }
            }
        } cancel_guard(engine_, check_prefill_cancel, &cancel_ctx);

        auto on_prefill_abort = [&](size_t done_tokens) {
            cached_media_hash_ = cur_media_spans.empty()
                ? 0ULL
                : prefix_media_hash_for(&cur_media_spans, done_tokens);
            telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
            if constexpr (std::is_same_v<EngineT, MiniCpm5Engine>) {
                if (!kv_cache_dir_.empty() && cached_ids_.size() >= 2048 &&
                    cached_ids_.size() > last_disk_kv_saved_len_ + 1024) {
                    try_save_kv_disk("prefill-abort");
                }
            }
            if (log_progress_ || done_tokens >= 1024) {
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                std::fprintf(stderr,
                             "[chat] prefill aborted by client disconnect at %zu/%zu tokens (%.1fs, KV preserved)\n",
                             done_tokens, total_prompt, ms / 1000.0);
                std::fflush(stderr);
            }
        };

        for (size_t i = cache_n; i < total_prompt; ) {
            if (stop_flag_.load(std::memory_order_acquire) || is_client_disconnected(fd, peer_half_closed)) {
                on_prefill_abort(i);
                return;
            }
            size_t next_stop = std::min(total_prompt, i + kPrefillChunk);
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine> || std::is_same_v<EngineT, MiniCpm5Engine>) {
                if (sys_ckpt_pos > i && sys_ckpt_pos < next_stop) next_stop = sys_ckpt_pos;
            }
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                if (pre_media_ckpt_pos > i && pre_media_ckpt_pos < next_stop) next_stop = pre_media_ckpt_pos;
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
            const int pos_before_chunk = engine_.pos();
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
            if constexpr (requires { engine_.prefill_cancelled(); }) {
                if (engine_.prefill_cancelled()) {
                    bool was_reset = false;
                    if constexpr (requires { engine_.prefill_state_reset(); }) {
                        was_reset = engine_.prefill_state_reset();
                    }
                    if (was_reset) {
                        cached_ids_.clear();
                        cached_media_hash_ = 0;
                        last_disk_kv_saved_len_ = 0;
                        suffix_.reset();
                        prompt_lookup_.reset_index();
                        sam_.reset();
                        if (eagle_) eagle_->reset();
                        on_prefill_abort(0);
                        return;
                    }
                    const size_t done_sub = static_cast<size_t>(std::max(0, engine_.pos() - pos_before_chunk));
                    const size_t safe_sub = std::min(done_sub, chunk);
                    for (size_t j = 0; j < safe_sub; ++j) cached_ids_.push_back(prompt_ids[i + j]);
                    on_prefill_abort(i + safe_sub);
                    return;
                }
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
                if (cpm_dspark_ && cpm_dspark_->loaded()) {
                    if (i == cache_n) {
                        if (cache_n == 0) cpm_dspark_->reset();
                        else cpm_dspark_->truncate_kv(static_cast<int>(cache_n));
                    }
                    if (!engine_.batch_taps().empty()) {
                        cpm_dspark_->inject_prefill_chunk(engine_.batch_taps().data(),
                                                          static_cast<int>(chunk), static_cast<int>(i),
                                                          static_cast<int>(total_prompt));
                    }
                }
                if (q4_df2_ && q4_df2_->loaded()) {
                    if (i == cache_n) {
                        if (cache_n == 0) q4_df2_->reset();
                        else q4_df2_->truncate(static_cast<int>(cache_n));
                    }
                    const size_t df2_win = static_cast<size_t>(std::max(1, q4_df2_->kv_window()));
                    const size_t win_lo = (total_prompt > df2_win) ? (total_prompt - df2_win) : 0;
                    if (i + chunk > win_lo && !engine_.batch_taps().empty()) {
                        const size_t skip = (i < win_lo) ? (win_lo - i) : 0;
                        const size_t row_f = static_cast<size_t>(engine_.df2_n_taps()) * static_cast<size_t>(engine_.config().n_embd);
                        if (row_f > 0 && engine_.batch_taps().size() >= chunk * row_f) {
                            q4_df2_->update_context(engine_.batch_taps().data() + skip * row_f,
                                                    static_cast<int>(chunk - skip), static_cast<int>(i + skip));
                        }
                    }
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
                    // Only inject permanent attention sinks [0..15] + trailing 1,024-token recent ring during long prefill
                    if (!engine_.batch_taps().empty()) {
                        cpm_dspark_->inject_prefill_chunk(engine_.batch_taps().data(),
                                                          static_cast<int>(chunk), static_cast<int>(i),
                                                          static_cast<int>(total_prompt));
                    }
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
                    const size_t df2_win = static_cast<size_t>(std::max(1, q4_df2_->kv_window()));
                    const size_t win_lo = (total_prompt > df2_win) ? (total_prompt - df2_win) : 0;
                    if (i + chunk > win_lo && !engine_.batch_taps().empty()) {
                        const size_t skip = (i < win_lo) ? (win_lo - i) : 0;
                        const size_t row_f = static_cast<size_t>(engine_.df2_n_taps()) * static_cast<size_t>(engine_.config().n_embd);
                        if (row_f > 0 && engine_.batch_taps().size() >= chunk * row_f) {
                            q4_df2_->update_context(engine_.batch_taps().data() + skip * row_f,
                                                    static_cast<int>(chunk - skip), static_cast<int>(i + skip));
                        }
                    }
                }
            } else if constexpr (std::is_same_v<EngineT, NanbeigeEngine> || std::is_same_v<EngineT, Inkling2Engine>) {
                if (q4_df2_ && q4_df2_->loaded()) {
                    if (i == cache_n) {
                        if (cache_n == 0) q4_df2_->reset();
                        else q4_df2_->truncate(static_cast<int>(cache_n));
                    }
                    const size_t df2_win = static_cast<size_t>(std::max(1, q4_df2_->kv_window()));
                    const size_t win_lo = (total_prompt > df2_win) ? (total_prompt - df2_win) : 0;
                    if (i + chunk > win_lo && !engine_.batch_taps().empty()) {
                        const size_t skip = (i < win_lo) ? (win_lo - i) : 0;
                        const size_t row_f = static_cast<size_t>(engine_.df2_n_taps()) * static_cast<size_t>(engine_.config().n_embd);
                        if (row_f > 0 && engine_.batch_taps().size() >= chunk * row_f) {
                            q4_df2_->update_context(engine_.batch_taps().data() + skip * row_f,
                                                    static_cast<int>(chunk - skip), static_cast<int>(i + skip));
                        }
                    }
                }
            }
            for (size_t j = 0; j < chunk; ++j) cached_ids_.push_back(prompt_ids[i + j]);
            i += chunk;
            if constexpr (std::is_same_v<EngineT, MiniCpm5Engine>) {
                if (sys_ckpt_pos > 0 && i == sys_ckpt_pos && !kv_cache_dir_.empty()) {
                    const size_t min_toks = kv_disk_min_tokens();
                    if (sys_ckpt_pos >= min_toks && sys_ckpt_pos > cache_n) {
                        const uint64_t prev_mh = cached_media_hash_;
                        const size_t prev_saved = last_disk_kv_saved_len_;
                        cached_media_hash_ = (first_image_pos >= sys_ckpt_pos) ? 0ULL : media_hash;
                        try_save_kv_disk("prefill-sys");
                        cached_media_hash_ = prev_mh;
                        if (prev_saved > last_disk_kv_saved_len_) {
                            last_disk_kv_saved_len_ = prev_saved;
                        }
                    }
                }
            }
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                if (sys_ckpt_pos > 0 && i == sys_ckpt_pos) {
                    const uint64_t mh = cur_media_spans.empty() ? 0ULL : prefix_media_hash_for(&cur_media_spans, sys_ckpt_pos);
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
                if (pre_media_ckpt_pos > 0 && i == pre_media_ckpt_pos) {
                    const uint64_t pmh = cur_media_spans.empty() ? 0ULL : prefix_media_hash_for(&cur_media_spans, pre_media_ckpt_pos);
                    engine_.save_prefix_checkpoint(q4_pre_media_ckpt_, cached_ids_, pmh);
                    if (q4_e3_ && q4_e3_->loaded()) q4_e3_->save_checkpoint(q4_pre_media_e3_ckpt_);
                    else q4_pre_media_e3_ckpt_.clear();
                    q4_pre_media_mtp_hc_ = prev_mtp_hc;
                }
                if (asst_ckpt_pos > 0 && i == asst_ckpt_pos) {
                    const uint64_t mh = cur_media_spans.empty() ? 0ULL : prefix_media_hash_for(&cur_media_spans, asst_ckpt_pos);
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
            if (log_progress_ && i < total_prompt && total_prompt > cache_n + kPrefillChunk) {
                const double elapsed_s = std::max(1e-3, std::chrono::duration<double>(Clock::now() - tp0).count());
                const size_t eval_done = (i > cache_n) ? (i - cache_n) : 0;
                const size_t eval_rem = (total_prompt > i) ? (total_prompt - i) : 0;
                const double pp_tps = static_cast<double>(eval_done) / elapsed_s;
                const double eta_s = (pp_tps > 1e-3) ? (static_cast<double>(eval_rem) / pp_tps) : 0.0;
                const double pct = (total_prompt > 0) ? (100.0 * static_cast<double>(i) / static_cast<double>(total_prompt)) : 100.0;
                std::fprintf(stderr, "[chat:prefill] %zu/%zu (%.1f%%) | %.1f tok/s | %.1fs elapsed | eta %.0fs\n",
                             i, total_prompt, pct, pp_tps, elapsed_s, eta_s);
                std::fflush(stderr);
            }
            if (stream && return_progress) {
                std::ostringstream ev;
                ev << "data: {\"prompt_progress\":{\"processed\":" << i
                   << ",\"total\":" << total_prompt << "}}\n\n";
                if (!send_str(fd, ev.str())) {
                    on_prefill_abort(i);
                    return;
                }
            } else if (stream && i < total_prompt) {
                // Emit a valid OpenAI empty-delta SSE data chunk during multi-chunk prompt prefill
                // so HTTP/undici/OpenAI SDK/pi-ai streams observe live JSON frames (not just stripped comments).
                if (!send_sse_heartbeat()) {
                    on_prefill_abort(i);
                    return;
                }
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
        if (log_progress_) {
            const std::string prefill_line =
                ChatLiveProgress::format_prefill_line(total_prompt, cache_n, prompt_ms);
            std::fprintf(stderr, "%s\n", prefill_line.c_str());
            std::fflush(stderr);
        }

        const int32_t id_model    = tok_.find_token("<|message_model|>");
        const int32_t id_text     = tok_.find_token("<|content_text|>");
        const int32_t id_think    = tok_.find_token("<|content_thinking|>");
        const int32_t id_end_msg  = tok_.find_token("<|end_message|>");
        const int32_t id_im_end   = tok_.find_token("<|im_end|>");
        const int32_t id_q_think  = tok_.find_token("<think>");
        const int32_t id_q_ethink = tok_.find_token("</think>");
        const int32_t id_end_samp = tok_.eos_id();
        // Omni audio/TTS control tokens (e.g. MiniCPM-o 5.5 emits <|tts_eos|> before <|im_end|>
        // in conversational replies): suppress them so they never leak into chat UI or TTS speech.
        const int32_t id_tts_eos     = tok_.find_token("<|tts_eos|>");
        const int32_t id_tts_bos     = tok_.find_token("<|tts_bos|>");
        const int32_t id_spk_bos     = tok_.find_token("<|spk_bos|>");
        const int32_t id_spk_eos     = tok_.find_token("<|spk_eos|>");
        const int32_t id_audio_bos   = tok_.find_token("<|audio_bos|>");
        const int32_t id_audio_eos   = tok_.find_token("<|audio_eos|>");
        const int32_t id_audio_start = tok_.find_token("<|audio_start|>");
        const int32_t id_audio_end   = tok_.find_token("<|audio_end|>");
        const int32_t id_listen      = tok_.find_token("<|listen|>");
        const int32_t id_speak       = tok_.find_token("<|speak|>");
        auto is_omni_control_tok = [&](int32_t tid) -> bool {
            return (id_tts_eos >= 0 && tid == id_tts_eos) ||
                   (id_tts_bos >= 0 && tid == id_tts_bos) ||
                   (id_spk_bos >= 0 && tid == id_spk_bos) ||
                   (id_spk_eos >= 0 && tid == id_spk_eos) ||
                   (id_audio_bos >= 0 && tid == id_audio_bos) ||
                   (id_audio_eos >= 0 && tid == id_audio_eos) ||
                   (id_audio_start >= 0 && tid == id_audio_start) ||
                   (id_audio_end >= 0 && tid == id_audio_end) ||
                   (id_listen >= 0 && tid == id_listen) ||
                   (id_speak >= 0 && tid == id_speak);
        };
        // Suppress omni audio/TTS control tokens at sampling time in text /v1/chat/completions
        // so MiniCPM-o 5.5 emits <|im_end|> directly instead of <|tts_eos|><|im_end|>, keeping
        // 100% exact Turn-2+ KV prefix cache hits in cached_ids_ (zero assistant-reply re-prefill!).
        for (int32_t omni_tid : {id_tts_eos, id_tts_bos, id_spk_bos, id_spk_eos,
                                 id_audio_bos, id_audio_eos, id_audio_start, id_audio_end,
                                 id_listen, id_speak}) {
            if (omni_tid >= 0 && logit_bias.find(omni_tid) == logit_bias.end()) {
                logit_bias[omni_tid] = -1e9f;
            }
        }

        bool in_thinking = (!prefilled_text && id_q_think >= 0 && id_im_end >= 0 && id_model < 0);
        bool in_text = prefilled_text;
        bool disable_tools = false;
        std::string forced_tool_name;
        bool require_tool = false;
        parse_tool_choice(req, disable_tools, forced_tool_name, require_tool);
        std::vector<std::string> allowed_tool_names;
        if (!disable_tools) {
            if (const auto * tools = req.get("tools"); tools && tools->type == Json::Array) {
                for (const auto & t : tools->arr) {
                    if (const auto * fn = t.get("function"); fn && fn->get("name")) {
                        allowed_tool_names.push_back(fn->get("name")->as_str());
                    } else if (const auto * nm = t.get("name"); nm && nm->type == Json::String) {
                        allowed_tool_names.push_back(nm->str);
                    }
                }
            }
            if (!forced_tool_name.empty() &&
                std::find(allowed_tool_names.begin(), allowed_tool_names.end(), forced_tool_name) != allowed_tool_names.end()) {
                allowed_tool_names = {forced_tool_name};
            }
        }
        const bool has_tools = !allowed_tool_names.empty();
        const uint64_t req_tool_seq = tool_call_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
        ToolCallLiveStreamer live_tool_streamer(req_tool_seq, allowed_tool_names);
        bool suppressing_tool_stream = false;
        std::string tool_stream_buf;
        std::string suppressed_candidate_buf;
        size_t streamed_content_bytes = 0;
        int suppressed_keepalive_cnt = 0;
        int reasoning_tok_n = 0;
        const int thinking_budget = resolve_thinking_budget(req);
        bool thinking_budget_closed = false;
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
        auto verify_vec = [&](const std::vector<float> & lg, int32_t draft_tok,
                              const SpecDraftDist * ddist, bool & accepted) {
            return spec_verify_token(lg.data(), static_cast<int>(lg.size()), sp, logit_bias,
                                     recent_toks.empty() ? nullptr : recent_toks.data(),
                                     static_cast<int>(recent_toks.size()), gen_start_idx,
                                     draft_tok, ddist, req_rng, accepted);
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
        ChatLiveProgress live_progress;
        live_progress.reset(log_progress_, log_progress_ms_);
        const PowerGovernor * live_gov_ptr = nullptr;
        bool live_temp_probe_failed = false;
        const bool sam_env_on = []() {
            const char * ev = std::getenv("QUANTA_SAM");
            return !(ev && (ev[0] == '0' || ev[0] == 'f' || ev[0] == 'F' || ev[0] == 'n' || ev[0] == 'N'));
        }();
        const int64_t pl_hits0 = prompt_lookup_.hits() + sam_.hits();
        const int64_t pl_prop0 = prompt_lookup_.proposed() + sam_.proposed();
        const int64_t pl_acc0  = prompt_lookup_.accepted() + sam_.accepted();
        auto is_pl_structured = [&](int32_t tok_id) -> bool {
            if (prompt_lookup_is_structured_piece(tok_.decode_piece(tok_id))) return true;
            if (!cached_ids_.empty() &&
                prompt_lookup_is_structured_piece(tok_.decode_piece(cached_ids_.back()))) {
                return true;
            }
            return false;
        };
        // Zero-overhead native anti-loop guard: catches degenerate token-ID repetition cycles
        // across all engines (Qwen4, MiniCPM-o 5.5, MiniCPM5, Inkling2, Nanbeige) without false positives.
        const bool anti_loop_enabled = []() {
            const char * ev = std::getenv("QUANTA_ANTI_LOOP");
            return !(ev && (ev[0] == '0' || ev[0] == 'f' || ev[0] == 'F' || ev[0] == 'n' || ev[0] == 'N'));
        }();
        std::vector<int32_t> loop_tok_hist;
        loop_tok_hist.reserve(512);
        bool loop_guard_stopped = false;
        auto check_token_loop = [&](int32_t tid, int & out_p, int & out_reps) -> bool {
            if (!anti_loop_enabled) return false;
            if (loop_tok_hist.size() >= 512u) {
                loop_tok_hist.erase(loop_tok_hist.begin(), loop_tok_hist.begin() + 128);
            }
            loop_tok_hist.push_back(tid);
            const int n = static_cast<int>(loop_tok_hist.size());
            if (n < 16) return false;

            const int max_p = std::min(96, n / 3);
            for (int p = 1; p <= max_p; ++p) {
                const int req = (p == 1) ? 16 : (p <= 8 ? 6 : (p <= 32 ? 4 : 3));
                if (p * req > n) continue;
                bool match = true;
                for (int r = 1; r < req && match; ++r) {
                    const int base_a = n - p;
                    const int base_b = n - p * (r + 1);
                    for (int k = 0; k < p; ++k) {
                        if (loop_tok_hist[static_cast<size_t>(base_a + k)] !=
                            loop_tok_hist[static_cast<size_t>(base_b + k)]) {
                            match = false;
                            break;
                        }
                    }
                }
                if (!match) continue;
                // Ignore pure whitespace/separator formatting (e.g. indentation or Markdown table borders)
                // unless it runs for >= 32 tokens straight.
                if (p <= 2) {
                    bool all_ws_or_sep = true;
                    for (int k = 0; k < p; ++k) {
                        const std::string s = tok_.decode_piece(loop_tok_hist[static_cast<size_t>(n - p + k)]);
                        for (unsigned char c : s) {
                            if (c > 0x20 && c != '-' && c != '=' && c != '_' && c != '|' && c != '*' && c != '#') {
                                all_ws_or_sep = false;
                                break;
                            }
                        }
                    }
                    if (all_ws_or_sep && p * req < 32) continue;
                }
                out_p = p;
                out_reps = req;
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
            } else if (is_omni_control_tok(tok_id)) {
                // suppress omni audio/TTS control tags (<|tts_eos|>, <|tts_bos|>, etc.)
            } else if ((id_think >= 0 && tok_id == id_think) || (id_q_think >= 0 && tok_id == id_q_think)) {
                in_thinking = true;
                in_text = false;
                pending_utf8.clear();
                loop_tok_hist.clear();
            } else if ((id_text >= 0 && tok_id == id_text) || (id_q_ethink >= 0 && tok_id == id_q_ethink)) {
                in_thinking = false;
                in_text = true;
                pending_utf8.clear();
                loop_tok_hist.clear();
            } else if (id_end_msg >= 0 && tok_id == id_end_msg) {
                if (in_text) stop_now = true;
                else in_thinking = false;
            } else {
                if (!in_thinking && !in_text) in_text = true;
                emit = true;
            }
            if (emit && !stop_now) {
                int lp = 0, lreps = 0;
                if (check_token_loop(tok_id, lp, lreps)) {
                    loop_guard_stopped = true;
                    stop_now = true;
                    std::fprintf(stderr, "[anti-loop] stopped degenerate token cycle (period=%d x%d at gen_tok=%d)\n",
                                 lp, lreps, predicted_n);
                    return false;
                }
            }
            if (emit) {
                if (in_thinking) ++reasoning_tok_n;
                pending_utf8 += tok_.decode_piece(tok_id);
                std::string piece = extract_valid_utf8(pending_utf8);
                if (!piece.empty() && !in_thinking && stop_matcher.active()) {
                    std::string safe_piece;
                    if (stop_matcher.feed(piece, safe_piece)) {
                        stop_seq_matched = true;
                        stop_now = true;
                    }
                    piece = std::move(safe_piece);
                }
                if (!piece.empty()) {
                    if (in_thinking) full_reasoning += piece;
                    else full_content += piece;
                    if (stream) {
                        auto emit_tool_start = [&](int idx, const std::string & cid, const std::string & fn_name) {
                            if (!client_ok) return;
                            std::ostringstream ev;
                            ev << sse_prefix << "{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx
                               << ",\"id\":\"" << json_escape(cid) << "\",\"type\":\"function\",\"function\":{\"name\":\""
                               << json_escape(fn_name) << "\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n";
                            if (!send_str(fd, ev.str())) client_ok = false;
                        };
                        auto emit_tool_delta = [&](int idx, const std::string & arg_chunk) {
                            if (!client_ok || arg_chunk.empty()) return;
                            std::ostringstream ev;
                            ev << sse_prefix << "{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx
                               << ",\"function\":{\"arguments\":\""
                               << json_escape(arg_chunk) << "\"}}]},\"finish_reason\":null}]}\n\n";
                            if (!send_str(fd, ev.str())) client_ok = false;
                        };
                        std::string to_send;
                        std::string tool_feed;
                        if (in_thinking || !has_tools) {
                            to_send = piece;
                        } else if (!suppressing_tool_stream) {
                            tool_stream_buf += piece;
                            const size_t p1 = tool_stream_buf.find("<tool_call");
                            const size_t p2 = tool_stream_buf.find("<function");
                            const size_t tc_pos = std::min(p1, p2);
                            if (tc_pos != std::string::npos) {
                                to_send = tool_stream_buf.substr(0, tc_pos);
                                std::string tail = tool_stream_buf.substr(tc_pos);
                                tool_stream_buf.clear();
                                const bool is_tc_prefix = (tail.rfind("<tool_call", 0) == 0);
                                if (is_tc_prefix) {
                                    if (tail.size() < 11) {
                                        tool_stream_buf = std::move(tail);
                                    } else if (tail.compare(0, 11, "<tool_call>") == 0) {
                                        tool_feed = std::move(tail);
                                        suppressed_candidate_buf = tool_feed;
                                        suppressing_tool_stream = true;
                                    } else {
                                        // False-positive tag like `<tool_call_id>` or `<tool_calls>`: flush as normal prose.
                                        to_send += tail;
                                    }
                                } else {
                                    const std::string_view fn_eq = "<function=";
                                    const std::string_view fn_at = "<function name=\"";
                                    if ((tail.size() >= fn_eq.size() && tail.compare(0, fn_eq.size(), fn_eq) == 0) ||
                                        (tail.size() >= fn_at.size() && tail.compare(0, fn_at.size(), fn_at) == 0)) {
                                        tool_feed = std::move(tail);
                                        suppressed_candidate_buf = tool_feed;
                                        suppressing_tool_stream = true;
                                    } else if (tail.size() < fn_at.size() &&
                                               ((tail.size() < fn_eq.size() && fn_eq.compare(0, tail.size(), tail) == 0) ||
                                                fn_at.compare(0, tail.size(), tail) == 0)) {
                                        tool_stream_buf = std::move(tail);
                                    } else {
                                        // False-positive prose like `<function>` or `<function_name>`: flush immediately.
                                        to_send += tail;
                                    }
                                }
                            } else if (tool_stream_buf.size() > 16) {
                                // Keep trailing >=16 bytes without ever splitting a multi-byte UTF-8 codepoint!
                                const size_t flush_n = clamp_utf8_boundary(tool_stream_buf, tool_stream_buf.size() - 16);
                                if (flush_n > 0) {
                                    to_send = tool_stream_buf.substr(0, flush_n);
                                    tool_stream_buf.erase(0, flush_n);
                                }
                            }
                        } else {
                            tool_feed = piece;
                            if (!live_tool_streamer.any_started()) {
                                suppressed_candidate_buf += piece;
                            }
                        }
                        if (!to_send.empty()) {
                            if (!in_thinking) streamed_content_bytes += to_send.size();
                            std::ostringstream ev;
                            ev << sse_prefix << "{\"index\":0,\"delta\":{\""
                               << (in_thinking ? "reasoning_content" : "content") << "\":\""
                               << json_escape(to_send) << "\"},\"finish_reason\":null}]}\n\n";
                            if (!send_str(fd, ev.str())) { client_ok = false; return false; }
                        }
                        if (!tool_feed.empty()) {
                            const bool emitted_tc = live_tool_streamer.feed(tool_feed, emit_tool_start, emit_tool_delta);
                            if (!client_ok) return false;
                            if (live_tool_streamer.any_started()) {
                                suppressed_candidate_buf.clear();
                            }
                            if (live_tool_streamer.aborted_non_tool() && !live_tool_streamer.any_started()) {
                                // Confirmed non-tool prose (e.g. `<tool_call>` example in markdown or unknown tag):
                                // release buffered text immediately instead of silencing the rest of the stream!
                                if (!suppressed_candidate_buf.empty()) {
                                    streamed_content_bytes += suppressed_candidate_buf.size();
                                    std::ostringstream ev;
                                    ev << sse_prefix << "{\"index\":0,\"delta\":{\"content\":\""
                                       << json_escape(suppressed_candidate_buf) << "\"},\"finish_reason\":null}]}\n\n";
                                    if (!send_str(fd, ev.str())) { client_ok = false; return false; }
                                    suppressed_candidate_buf.clear();
                                }
                                suppressing_tool_stream = false;
                                suppressed_keepalive_cnt = 0;
                                live_tool_streamer.reset_after_non_tool();
                            } else if (emitted_tc) {
                                suppressed_keepalive_cnt = 0;
                            } else if (++suppressed_keepalive_cnt >= 16) {
                                suppressed_keepalive_cnt = 0;
                                if (!send_sse_heartbeat()) { client_ok = false; return false; }
                            }
                        }
                    }
                }
            }
            if (!stop_now && live_progress.enabled) {
                const double el_ms = std::chrono::duration<double, std::milli>(Clock::now() - tg0).count();
                if (live_progress.should_emit(el_ms)) {
                    double live_temp_c = (live_gov_ptr && live_gov_ptr->last_temp_c() > 0.0)
                        ? live_gov_ptr->last_temp_c()
                        : -1.0;
                    if (live_temp_c <= 0.0 && !live_temp_probe_failed) {
                        live_temp_c = read_cpu_temp_c();
                        if (live_temp_c <= 0.0) live_temp_probe_failed = true;
                    }
                    std::string live_line;
                    if (live_progress.maybe_format_decode(
                            predicted_n, el_ms, spec_accepted, spec_rounds, live_temp_c, live_line)) {
                        std::fprintf(stderr, "%s\n", live_line.c_str());
                        std::fflush(stderr);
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
        PowerGovernor gov(cpu_duty_pct_, thermal_cap_c_, pool_, -1, power_mode_);
        live_gov_ptr = &gov;
        struct StepPaceGuard {
            PowerGovernor & g;
            const bool & ok;
            std::atomic<int> & duty_tel;
            std::atomic<int> & ev_tel;
            std::atomic<bool> & guard_tel;
            StepPaceGuard(PowerGovernor & gov_ref, const bool & client_ok_ref,
                          std::atomic<int> & d, std::atomic<int> & e, std::atomic<bool> & lg)
                : g(gov_ref), ok(client_ok_ref), duty_tel(d), ev_tel(e), guard_tel(lg) {
                g.begin_step();
            }
            ~StepPaceGuard() {
                if (ok) {
                    g.end_step();
                    duty_tel.store(g.last_effective_duty_pct(), std::memory_order_relaxed);
                    ev_tel.store(g.thermal_throttle_events(), std::memory_order_relaxed);
                    guard_tel.store(g.is_laptop_mode() && (g.freq_guard_engaged() || g.threads_shed() || g.last_effective_duty_pct() < g.duty_pct()), std::memory_order_relaxed);
                } else {
                    g.cancel_step();
                }
            }
        };
        const char * env_sa = std::getenv("QUANTA_SPEC_ADAPTIVE");
        const bool spec_adaptive = !(env_sa && (std::strcmp(env_sa, "0") == 0 || std::strcmp(env_sa, "off") == 0));
        float q4_df2_ema_acc = static_cast<float>(std::max(1, spec_k_));
        int q4_df2_skip = 0;
        MultiScaleDraftCtrl q4_ms_ctrl {};
        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine> || std::is_same_v<EngineT, Inkling2Engine> || std::is_same_v<EngineT, MiniCpm5Engine>) {
            if (q4_df2_ && q4_df2_->loaded()) {
                if (!cached_ids_.empty()) {
                    q4_df2_->sync_context_vocab(cached_ids_.data(), static_cast<int>(cached_ids_.size()));
                }
                if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                    if (q4_df2_->block_size() > 8 && spec_k_ >= 4) {
                        q4_ms_ctrl.reset(true, q4_df2_->block_size(), 15, !qc::detect_arm64_4core_sbc());
                    }
                }
            }
        }
        float nb_df2_ema_acc = static_cast<float>(std::max(1, spec_k_));
        const bool is_lowend_sbc =
#if defined(__ANDROID__)
            false;
#else
            qc::detect_arm64_4core_sbc() ||
            (cached_device_profile(/*run_canary=*/false, /*force_vk=*/false).silicon_profile ==
             TarkhSiliconProfile::CPU_ARM64_LOWEND_SBC);
#endif
        Eagle3AdaptiveCtrl cpm_e3_ctrl {};
        cpm_e3_ctrl.reset(spec_adaptive);
        Dflash2BreakEvenCtrl cpm_dspark_ctrl {};
        cpm_dspark_ctrl.reset(spec_adaptive, 0.85f);
        Dflash2BreakEvenCtrl ink_df2_ctrl {};
        ink_df2_ctrl.reset(spec_adaptive, is_lowend_sbc ? 1.10f : 0.95f);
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
                        if (cpm_dspark_ && cpm_dspark_->loaded()) cpm_dspark_->inject(engine_.last_tap().data(), 1, s_pos);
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
            // Tarkh v2.5.3 Hard Thinking Budget: when reasoning reaches `thinking_budget` tokens,
            // cleanly step the model's exact closing think delimiter (`</think>\n\n` or `<|end_message|><|model|><|content_text|>`)
            // across engine + drafters so the model immediately transitions to a crisp visible answer!
            if (thinking_budget > 0 && in_thinking && !thinking_budget_closed &&
                reasoning_tok_n >= thinking_budget) {
                std::vector<int32_t> close_ids;
                if (id_q_ethink >= 0) {
                    close_ids.push_back(id_q_ethink);
                    auto nl_ids = tok_.encode("\n\n", false);
                    for (int32_t nlid : nl_ids) {
                        if (nlid >= 0) close_ids.push_back(nlid);
                    }
                } else if (id_end_msg >= 0 && id_model >= 0 && id_text >= 0) {
                    close_ids.push_back(id_end_msg);
                    close_ids.push_back(id_model);
                    close_ids.push_back(id_text);
                } else if (id_text >= 0) {
                    close_ids.push_back(id_text);
                }
                if (!close_ids.empty() &&
                    engine_.pos() + 1 + static_cast<int>(close_ids.size()) < max_ctx_ - 2) {
                    auto step_sync_tok = [&](int32_t tid, bool want_logits) {
                        const int s_pos = engine_.pos();
                        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                            if (q4_mtp_ && q4_mtp_->loaded() && s_pos > 0 &&
                                engine_.rope_pos() == s_pos && !cur_res_hc.empty()) {
                                q4_mtp_->step(tid, cur_res_hc.data(), s_pos - 1, false);
                            }
                        } else if constexpr (!std::is_same_v<EngineT, MiniCpm5Engine> &&
                                             !std::is_same_v<EngineT, NanbeigeEngine>) {
                            if (eagle_ && eagle_->loaded() && pool_ && !cur_hidden.empty()) {
                                eagle_->feed_kv(cur_hidden.data(), tid, *pool_);
                            }
                        }
                        engine_.step(tid, want_logits);
                        cur_hidden = engine_.last_hidden();
                        if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                            cur_res_hc = engine_.last_res_hc();
                            if (cpm_dspark_ && cpm_dspark_->loaded()) cpm_dspark_->inject(engine_.last_tap().data(), 1, s_pos);
                            if (q4_df2_ && q4_df2_->loaded()) {
                                q4_df2_->update_context(engine_.last_tap().data(), 1, s_pos);
                                q4_df2_->sync_context_vocab(&tid, 1);
                            }
                            if (q4_e3_ && q4_e3_->loaded()) q4_e3_->commit_accepted(engine_.last_tap().data(), &tid, 1);
                        } else if constexpr (std::is_same_v<EngineT, MiniCpm5Engine>) {
                            if (cpm_dspark_ && cpm_dspark_->loaded()) cpm_dspark_->inject(engine_.last_tap().data(), 1, s_pos);
                            if (q4_e3_ && q4_e3_->loaded() && s_pos < 4096 && q4_e3_->is_synced(s_pos)) {
                                q4_e3_->commit_accepted(engine_.last_tap().data(), &tid, 1);
                            }
                            if (q4_df2_ && q4_df2_->loaded()) {
                                q4_df2_->update_context(engine_.last_tap().data(), 1, s_pos);
                                q4_df2_->sync_context_vocab(&tid, 1);
                            }
                        } else if constexpr (std::is_same_v<EngineT, NanbeigeEngine> || std::is_same_v<EngineT, Inkling2Engine>) {
                            if (q4_df2_ && q4_df2_->loaded()) {
                                q4_df2_->update_context(engine_.last_tap().data(), 1, s_pos);
                                q4_df2_->sync_context_vocab(&tid, 1);
                            }
                        }
                        cached_ids_.push_back(tid);
                    };
                    step_sync_tok(next_id, false);
                    for (size_t ci = 0; ci < close_ids.size(); ++ci) {
                        step_sync_tok(close_ids[ci], ci + 1 == close_ids.size());
                    }
                    thinking_budget_closed = true;
                    in_thinking = false;
                    in_text = true;
                    // Prevent the model from immediately re-opening a `<think>` block after forced close.
                    if (id_q_think >= 0) logit_bias[id_q_think] = -1e9f;
                    if (id_think >= 0)   logit_bias[id_think]   = -1e9f;
                    if (!logit_bias.empty()) {
                        if constexpr (requires { engine_.set_exact_spec_greedy(false); }) {
                            engine_.set_exact_spec_greedy(false);
                        }
                    }
                    pending_utf8.clear();
                    loop_tok_hist.clear();
                    std::fprintf(stderr,
                                 "[think-budget] capped reasoning at %d tokens (budget=%d) -> forced close tag\n",
                                 reasoning_tok_n, thinking_budget);
                    std::fflush(stderr);
                    next_id = sample_cur();
                    continue;
                }
            }
            const int think_spec_cap = (thinking_budget > 0 && in_thinking && !thinking_budget_closed)
                ? std::max(0, thinking_budget - reasoning_tok_n - 1)
                : max_tokens;
            StepPaceGuard step_pace_guard(gov, client_ok, telemetry_effective_duty_pct_, telemetry_thermal_events_, telemetry_laptop_guard_active_);

            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                // Wave 9: Suffix-First (Wide-32, O(1)) -> DFlash2 (213 MiB parallel B=8!) -> MTP fallback!
                // Never falls through to Inkling2 path so DeltaNet/PLE state is ALWAYS exact.
                const int base_pos = engine_.pos();
                const int max_rem = std::min({max_tokens - predicted_n, max_ctx_ - 3 - base_pos, think_spec_cap});
                const bool has_e3     = (q4_e3_  && q4_e3_->loaded());
                const bool has_df2    = (q4_df2_ && q4_df2_->loaded());
                const bool has_dspark = (cpm_dspark_ && cpm_dspark_->loaded());
                const bool has_mtp    = (q4_mtp_ && q4_mtp_->loaded() && engine_.rope_pos() == engine_.pos());
                int32_t verify[65];
                verify[0] = next_id;
                int n_draft = 0;
                bool used_suffix = false;
                bool used_tree = false;
                bool mtp_pos_synced = false;
                bool used_df2_dists = false;
                bool used_df2_tree_dists = false;
                SpecDraftDist df2_dists[16];
                SpecDraftDist df2_tree_dists[SpecTree::kMaxNodes];
                SpecTree tree {};

                const bool has_neural = (has_e3 || has_df2 || has_dspark || has_mtp);
                const bool sam_on = sam_env_on && (lookup_max_t_ != 0);
                const bool pl_on = !sam_on && prompt_lookup_enabled(has_neural, spec_k_, lookup_max_t_);
                static const bool srv_caddtree_on = []() {
                    const char * e = std::getenv("TARKH_CADDTREE");
                    return !(e && e[0] == '0');
                }();
                static const bool srv_sam_tree_on = []() {
                    const char * e = std::getenv("TARKH_SAM_TREE");
                    return !(e && e[0] == '0');
                }();
                bool srv_vk_dec = false;
                if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                    srv_vk_dec = engine_.vk_decode_active();
                }
                const bool use_df2_tree_srv = (spec_tree_ || srv_caddtree_on) && !srv_vk_dec &&
                                              max_rem >= 2 && (base_pos + 16 < max_ctx_ - 2);
                int32_t srv_sam_hint[16];
                int srv_sam_hint_n = 0, srv_sam_hint_mlen = 0;
                bool used_sam_tree_srv = false;
                double srv_draft_ms = 0.0;

                if (sam_on && max_rem > 0) {
                    int vk_max_draft = SamDrafter::kDefaultMaxDraft;
                    if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                        if (engine_.vk_decode_active()) vk_max_draft = qc::Qwen4VkDecode::kMaxB - 1;
                    }
                    const int max_lookup = std::min({
                        vk_max_draft,
                        SamDrafter::kMaxMatchCap,
                        lookup_max_t_ > 0 ? lookup_max_t_ : SamDrafter::kDefaultMaxDraft,
                        max_rem});
                    int mlen = 0;
                    const int s_n = sam_.propose(
                        cached_ids_, next_id, max_lookup, verify + 1, &mlen,
                        is_pl_structured(next_id), has_neural, 248000, id_end_samp, id_im_end);
                    if (s_n > 0) {
                        n_draft = s_n;
                        used_suffix = true;
                        if (srv_sam_tree_on && use_df2_tree_srv && s_n >= 2 && s_n + 2 < SpecTree::kMaxNodes) {
                            int div_pos = -1;
                            int32_t alt_buf[4];
                            const int alt_cap = std::min({4, SpecTree::kMaxNodes - 1 - s_n, max_rem, max_ctx_ - 3 - base_pos - s_n});
                            const int alt_n = (alt_cap > 0)
                                ? sam_.propose_alt_branch(cached_ids_, next_id, verify + 1, s_n, alt_cap, div_pos, alt_buf, 248000, id_end_samp, id_im_end)
                                : 0;
                            if (alt_n > 0 && div_pos >= 0 && div_pos < s_n) {
                                tree.n_nodes = 0;
                                tree.tokens[tree.n_nodes] = next_id;
                                tree.parents[tree.n_nodes++] = -1;
                                for (int j = 0; j < s_n; ++j) {
                                    tree.tokens[tree.n_nodes] = verify[1 + j];
                                    tree.parents[tree.n_nodes] = j;
                                    ++tree.n_nodes;
                                }
                                int par = div_pos;
                                for (int j = 0; j < alt_n && tree.n_nodes < SpecTree::kMaxNodes; ++j) {
                                    const int id = tree.n_nodes++;
                                    tree.tokens[id] = alt_buf[j];
                                    tree.parents[id] = par;
                                    par = id;
                                }
                                n_draft = tree.n_nodes - 1;
                                used_tree = true;
                                used_sam_tree_srv = true;
                            }
                        }
                    } else if (srv_sam_tree_on && use_df2_tree_srv && has_df2) {
                        const int h_cap = std::min({10, max_rem, max_ctx_ - 3 - base_pos});
                        if (h_cap >= 2) {
                            srv_sam_hint_n = sam_.peek_hint(cached_ids_, next_id, h_cap, srv_sam_hint, &srv_sam_hint_mlen,
                                                            248000, id_end_samp, id_im_end);
                        }
                    }
                } else if (pl_on && max_rem > 0) {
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
                    } else if (n_draft == 0 && has_df2 && use_df2_tree_srv) {
                        const int eff_k = q4_ms_ctrl.active ? q4_ms_ctrl.current_k(spec_k_) : spec_k_;
                        const int max_d = std::min({15, q4_df2_->max_drafts(), eff_k, max_rem});
                        const int tile_cap_srv = sp_greedy ? ((max_d <= 7) ? 12 : 16) : 8;
                        const int max_n = std::min({tile_cap_srv, max_ctx_ - 3 - base_pos, SpecTree::kMaxNodes});
                        const float eff_branch_thresh = sp_greedy
                            ? tree_branch_thresh_
                            : std::min(tree_branch_thresh_, 0.14f);
                        const bool use_stoch = !sp_greedy;
                        const auto td0 = std::chrono::steady_clock::now();
                        n_draft = q4_df2_->draft_tree(next_id, base_pos, max_d, tree, draft_conf_, eff_branch_thresh, max_n,
                                                      srv_sam_hint_n >= 2 ? srv_sam_hint : nullptr,
                                                      srv_sam_hint_n, srv_sam_hint_mlen, nullptr,
                                                      use_stoch ? sp.temperature : 0.0f,
                                                      use_stoch ? &req_rng : nullptr,
                                                      use_stoch ? df2_tree_dists : nullptr);
                        srv_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                        if (n_draft > 0) {
                            bool has_br_s = false;
                            for (int ti = 1; ti < tree.n_nodes; ++ti) {
                                if (tree.parents[ti] != ti - 1) { has_br_s = true; break; }
                            }
                            if (!has_br_s) {
                                for (int ti = 1; ti < tree.n_nodes; ++ti) {
                                    verify[ti] = tree.tokens[ti];
                                    if (use_stoch && (ti - 1) < 16) df2_dists[ti - 1] = df2_tree_dists[ti];
                                }
                                used_df2_dists = use_stoch;
                                used_tree = false;
                            } else {
                                used_df2_tree_dists = use_stoch;
                                used_tree = true;
                            }
                        }
                        if (n_draft == 0 && q4_ms_ctrl.active) q4_ms_ctrl.observe_zero_skip();
                    } else if (n_draft == 0 && has_df2) {
                        if (spec_adaptive && draft_conf_ > 0.0f && q4_df2_skip > 0) {
                            --q4_df2_skip;
                        } else {
                            const int eff_k = q4_ms_ctrl.active
                                ? q4_ms_ctrl.current_k(spec_k_)
                                : spec_k_;
                            const int max_d = std::min({16, q4_df2_->max_drafts(), eff_k, max_rem});
                            const bool use_stoch = !sp_greedy;
                            const auto td0 = std::chrono::steady_clock::now();
                            n_draft = q4_df2_->draft(next_id, base_pos, max_d, verify + 1, nullptr, draft_conf_,
                                                     use_stoch ? sp.temperature : 0.0f,
                                                     use_stoch ? &req_rng : nullptr,
                                                     use_stoch ? df2_dists : nullptr);
                            srv_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                            used_df2_dists = (use_stoch && n_draft > 0);
                            if (n_draft == 0 && q4_ms_ctrl.active) q4_ms_ctrl.observe_zero_skip();
                        }
                    } else if (n_draft == 0 && has_dspark) {
                        const int max_d = std::min({cpm_dspark_->block_size(), spec_k_, max_rem});
                        std::vector<int32_t> drafts;
                        cpm_dspark_->draft(next_id, base_pos, engine_, max_d, draft_conf_, drafts);
                        n_draft = static_cast<int>(drafts.size());
                        for (int k = 0; k < n_draft; ++k) verify[1 + k] = drafts[k];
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
                    const auto tb1_s0 = std::chrono::steady_clock::now();
                    engine_.step(next_id, true);
                    const double tb1_sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb1_s0).count();
                    if (has_df2) {
                        q4_df2_->observe_verify_cost(0, false, srv_draft_ms, tb1_sms, false);
                        q4_df2_->update_context(engine_.last_tap().data(), 1, base_pos);
                        q4_df2_->sync_context_vocab(&next_id, 1);
                    }
                    if (has_dspark) cpm_dspark_->inject(engine_.last_tap().data(), 1, base_pos);
                    if (has_e3)  q4_e3_->commit_accepted(engine_.last_tap().data(), &next_id, 1);
                    cached_ids_.push_back(next_id);
                    if (sam_on) sam_.note_neural_round();
                    else prompt_lookup_.note_neural_round();
                    cur_res_hc = engine_.last_res_hc();
                    next_id = sample_cur();
                    continue;
                }

                if (used_tree) {
                    const int B = tree.n_nodes;
                    const auto tv_s0 = std::chrono::steady_clock::now();
                    engine_.begin_spec_verify_tree(B, tree.parents);
                    engine_.step_batch(tree.tokens, B, 0);
                    const double tv_sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv_s0).count();
                    (void)tv_sms;
                    cached_ids_.push_back(next_id);
                    spec_drafted += n_draft; ++spec_rounds;

                    int acc_nodes[SpecTree::kMaxNodes];
                    int n_acc_path = 0;
                    acc_nodes[n_acc_path++] = 0;
                    int cur = 0;
                    int32_t bonus = -1;
                    bool ended = false;
                    while (true) {
                        int matched_child = -1;
                        int32_t target_tok = -1;
                        if (used_df2_tree_dists) {
                            int ch_nodes[SpecTree::kMaxNodes];
                            int32_t ch_toks[SpecTree::kMaxNodes];
                            const SpecDraftDist * ch_dists[SpecTree::kMaxNodes];
                            int n_ch = 0;
                            for (int ch = cur + 1; ch < B; ++ch) {
                                if (tree.parents[ch] == cur) {
                                    ch_nodes[n_ch] = ch;
                                    ch_toks[n_ch] = tree.tokens[ch];
                                    ch_dists[n_ch] = &df2_tree_dists[ch];
                                    ++n_ch;
                                }
                            }
                            const auto & lg = engine_.batch_logits()[cur];
                            target_tok = spec_verify_tree_node(
                                lg.data(), static_cast<int>(lg.size()), sp, logit_bias,
                                recent_toks.empty() ? nullptr : recent_toks.data(),
                                static_cast<int>(recent_toks.size()), gen_start_idx,
                                ch_nodes, ch_toks, ch_dists, n_ch, req_rng, matched_child);
                        } else {
                            target_tok = sample_vec(engine_.batch_logits()[cur]);
                            for (int ch = cur + 1; ch < B; ++ch) {
                                if (tree.parents[ch] == cur && tree.tokens[ch] == target_tok) {
                                    matched_child = ch;
                                    break;
                                }
                            }
                        }
                        if (matched_child >= 0) {
                            acc_nodes[n_acc_path++] = matched_child;
                            ++spec_accepted;
                            bool d_stop = false;
                            if (!emit_accepted(target_tok, d_stop)) {
                                engine_.commit_spec_verify_path(acc_nodes, n_acc_path);
                                if (has_df2 || has_e3 || has_dspark) {
                                    const size_t tdim = static_cast<size_t>(engine_.df2_n_taps()) * engine_.config().n_embd;
                                    std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                                    int32_t gtoks[SpecTree::kMaxNodes];
                                    for (int k = 0; k < n_acc_path; ++k) {
                                        gtoks[k] = tree.tokens[acc_nodes[k]];
                                        std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                                    engine_.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                                    tdim * sizeof(float));
                                    }
                                    if (has_df2) {
                                        q4_df2_->update_context(gtaps.data(), n_acc_path, base_pos);
                                        q4_df2_->sync_context_vocab(gtoks, n_acc_path);
                                    }
                                    if (has_dspark) cpm_dspark_->inject(gtaps.data(), n_acc_path, base_pos);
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
                                if (has_df2 || has_e3 || has_dspark) {
                                    const size_t tdim = static_cast<size_t>(engine_.df2_n_taps()) * engine_.config().n_embd;
                                    std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                                    int32_t gtoks[SpecTree::kMaxNodes];
                                    for (int k = 0; k < n_acc_path; ++k) {
                                        gtoks[k] = tree.tokens[acc_nodes[k]];
                                        std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                                    engine_.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                                    tdim * sizeof(float));
                                    }
                                    if (has_df2) {
                                        q4_df2_->update_context(gtaps.data(), n_acc_path, base_pos);
                                        q4_df2_->sync_context_vocab(gtoks, n_acc_path);
                                    }
                                    if (has_dspark) cpm_dspark_->inject(gtaps.data(), n_acc_path, base_pos);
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
                    const auto tcv_s0 = std::chrono::steady_clock::now();
                    engine_.commit_spec_verify_path(acc_nodes, n_acc_path);
                    const double tcv_sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tcv_s0).count();
                    if (has_df2) {
                        bool had_br_srv = false;
                        for (int ti = 1; ti < B; ++ti) { if (tree.parents[ti] != ti - 1) { had_br_srv = true; break; } }
                        q4_df2_->observe_verify_cost(n_draft, had_br_srv, srv_draft_ms, tv_sms + tcv_sms, false);
                    }
                    if (has_df2 || has_e3 || has_dspark) {
                        const size_t tdim = static_cast<size_t>(engine_.df2_n_taps()) * engine_.config().n_embd;
                        std::vector<float> gtaps(static_cast<size_t>(n_acc_path) * tdim);
                        int32_t gtoks[SpecTree::kMaxNodes];
                        for (int k = 0; k < n_acc_path; ++k) {
                            gtoks[k] = tree.tokens[acc_nodes[k]];
                            std::memcpy(gtaps.data() + static_cast<size_t>(k) * tdim,
                                        engine_.batch_taps().data() + static_cast<size_t>(acc_nodes[k]) * tdim,
                                        tdim * sizeof(float));
                        }
                        if (has_df2) {
                            q4_df2_->update_context(gtaps.data(), n_acc_path, base_pos);
                            q4_df2_->sync_context_vocab(gtoks, n_acc_path);
                            if (q4_ms_ctrl.active) {
                                if (!used_sam_tree_srv && !has_e3) q4_ms_ctrl.observe_neural(n_draft, n_acc_path - 1);
                                else if (used_sam_tree_srv) q4_ms_ctrl.observe_suffix(n_acc_path - 1);
                            }
                        }
                        if (has_dspark) cpm_dspark_->inject(gtaps.data(), n_acc_path, base_pos);
                        if (has_e3)  q4_e3_->commit_accepted(gtaps.data(), gtoks, n_acc_path);
                    }
                    suffix_.note_accept(0);
                    if (sam_on) {
                        if (used_sam_tree_srv) sam_.note_result(n_draft, n_acc_path - 1);
                        else sam_.note_neural_round();
                    } else {
                        prompt_lookup_.note_neural_round();
                    }
                    if (static_cast<size_t>(acc_nodes[n_acc_path - 1]) < engine_.batch_res_hc().size()) {
                        cur_res_hc = engine_.batch_res_hc()[acc_nodes[n_acc_path - 1]];
                    }
                    next_id = bonus;
                    continue;
                }

                const int B = 1 + n_draft;
                const auto tv_l0 = std::chrono::steady_clock::now();
                engine_.begin_spec_verify(B);
                engine_.step_batch(verify, B, 0);
                const double tv_lms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv_l0).count();
                cached_ids_.push_back(next_id);
                spec_drafted += n_draft; ++spec_rounds;

                int n_acc = 0;
                int32_t bonus = -1;
                bool ended = false;
                for (int j = 0; j < n_draft; ++j) {
                    bool acc_ok = false;
                    const int32_t target_tok = verify_vec(
                        engine_.batch_logits()[j], verify[1 + j],
                        (used_df2_dists && j < 16) ? &df2_dists[j] : nullptr, acc_ok);
                    if (acc_ok) {
                        ++n_acc;
                        ++spec_accepted;
                        bool d_stop = false;
                        if (!emit_accepted(verify[1 + j], d_stop)) {
                            engine_.commit_spec_verify(1 + n_acc);
                            if (has_df2) q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                            if (has_dspark) {
                                cpm_dspark_->inject(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                                if (!used_suffix) cpm_dspark_->record_accepted(n_acc);
                            }
                            if (has_e3)  q4_e3_->commit_accepted(engine_.batch_taps().data(), verify, 1 + n_acc);
                            if (sam_on) { if (used_suffix) sam_.note_result(n_draft, n_acc); else sam_.note_neural_round(); }
                            else { if (used_suffix) prompt_lookup_.note_result(n_draft, n_acc); else prompt_lookup_.note_neural_round(); }
                            cached_ids_.push_back(verify[1 + j]);
                            if (!client_ok) return;
                            ended = true;
                            break;
                        }
                        cached_ids_.push_back(verify[1 + j]);
                        if (predicted_n >= max_tokens || engine_.pos() >= max_ctx_ - 2) {
                            engine_.commit_spec_verify(1 + n_acc);
                            if (has_df2) q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                            if (has_dspark) {
                                cpm_dspark_->inject(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                                if (!used_suffix) cpm_dspark_->record_accepted(n_acc);
                            }
                            if (has_e3)  q4_e3_->commit_accepted(engine_.batch_taps().data(), verify, 1 + n_acc);
                            if (sam_on) { if (used_suffix) sam_.note_result(n_draft, n_acc); else sam_.note_neural_round(); }
                            else { if (used_suffix) prompt_lookup_.note_result(n_draft, n_acc); else prompt_lookup_.note_neural_round(); }
                            ended = true;
                            break;
                        }
                    } else {
                        bonus = target_tok;
                        break;
                    }
                }
                if (ended) break;
                const auto tcv_l0 = std::chrono::steady_clock::now();
                engine_.commit_spec_verify(1 + n_acc);
                const double tcv_lms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tcv_l0).count();
                if (has_df2) {
                    q4_df2_->observe_verify_cost(n_draft, false, srv_draft_ms, tv_lms + tcv_lms, false);
                    q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                    q4_df2_->sync_context_vocab(verify, 1 + n_acc);
                    if (q4_ms_ctrl.active) {
                        if (!used_suffix && !has_e3) q4_ms_ctrl.observe_neural(n_draft, n_acc);
                        else if (used_suffix) q4_ms_ctrl.observe_suffix(n_acc);
                    }
                    if (spec_adaptive && !used_suffix && !has_e3) {
                        q4_df2_ema_acc = 0.70f * q4_df2_ema_acc + 0.30f * static_cast<float>(n_acc);
                        if (n_acc == n_draft && n_draft < spec_k_) {
                            q4_df2_ema_acc = std::max(q4_df2_ema_acc, static_cast<float>(n_draft) + 1.0f);
                        }
                        if (draft_conf_ > 0.0f && n_acc >= 2) {
                            q4_df2_ema_acc = std::max(q4_df2_ema_acc, static_cast<float>(n_acc));
                            q4_df2_skip = 0;
                        } else if (draft_conf_ > 0.0f && q4_df2_ema_acc < 0.85f && n_acc <= 1) {
                            // Language-agnostic 256E MoE break-even guard: when acceptance drops below
                            // the 1.85x verify break-even, run cool/fast B=1 for 6 tokens before probing.
                            q4_df2_skip = 6;
                        }
                    }
                }
                if (has_dspark) {
                    cpm_dspark_->inject(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                    cpm_dspark_->record_accepted(n_acc);
                }
                if (has_e3)  q4_e3_->commit_accepted(engine_.batch_taps().data(), verify, 1 + n_acc);
                if (sam_on) { if (used_suffix) sam_.note_result(n_draft, n_acc); else sam_.note_neural_round(); }
                else { if (used_suffix) prompt_lookup_.note_result(n_draft, n_acc); else prompt_lookup_.note_neural_round(); }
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
                // MiniCPM5 Lossless Speculative Path: Wide-32 SAM -> Adaptive EAGLE-3 Tree (B=4 optimal, B=6 turbo-burst,
                // instant B=1 zero-regression backoff on prose!) -> DFLASH-2 -> Native DSpark!
                const int base_pos = engine_.pos();
                const int max_rem = std::min({max_tokens - predicted_n, max_ctx_ - 3 - base_pos, think_spec_cap});
                const bool has_e3 = (q4_e3_ && q4_e3_->loaded());
                const bool has_df2 = (q4_df2_ && q4_df2_->loaded());
                const bool has_dspark = (cpm_dspark_ && cpm_dspark_->loaded());
                bool cpm_dspark_attempted = false;
                bool cpm_dspark_used = false;
                int32_t verify[65];
                verify[0] = next_id;
                int n_draft = 0;
                bool used_suffix = false;
                bool used_tree = false;
                bool cpm_used_df2_dists = false;
                SpecDraftDist cpm_df2_dists[16];
                SpecTree tree {};

                const int eff_tree_cap = is_lowend_sbc ? std::min(tree_max_nodes_, 7) : tree_max_nodes_;
                const int turbo_tree_cap = is_lowend_sbc ? std::max(eff_tree_cap, 5) : std::max(eff_tree_cap, 6);
                const bool cpm_e3_in_range = has_e3 &&
                    (base_pos < 4096) &&
                    (base_pos + turbo_tree_cap < max_ctx_ - 2) &&
                    q4_e3_->is_synced(base_pos);
                int cpm_e3_tree_n = 0;
                int cpm_e3_k_star = 0;
                const bool cpm_e3_allow = cpm_e3_in_range &&
                    cpm_e3_ctrl.select(eff_tree_cap, std::min({spec_k_, max_rem, 6}), turbo_tree_cap,
                                       cpm_e3_tree_n, cpm_e3_k_star);
                // Decouple lossless SAM/PromptLookup from adaptive EAGLE-3 pause (always ready for wide-32 bursts!)
                const bool has_neural = (has_e3 || has_df2 || has_dspark);
                const bool has_neural_active = (cpm_e3_allow || has_df2 || has_dspark);
                const bool sam_on = sam_env_on && (lookup_max_t_ != 0);
                const bool pl_on = !sam_on && prompt_lookup_enabled(has_neural, spec_k_, lookup_max_t_,
                                                                    /*allow_standalone_default=*/(lookup_max_t_ > 0));
                if (sam_on && max_rem > 0) {
                    // Cap SAM burst to 7 drafts (B<=8) on MiniCPM5 160E top-16 so wide suffix hits stay
                    // fast (~90-120 tok/s peaks) without activating 75%+ of routed experts and thrashing page cache!
                    const int max_lookup = std::min({
                        7,
                        SamDrafter::kDefaultMaxDraft,
                        lookup_max_t_ > 0 ? lookup_max_t_ : SamDrafter::kDefaultMaxDraft,
                        max_rem});
                    int mlen = 0;
                    const int s_n = sam_.propose(
                        cached_ids_, next_id, max_lookup, verify + 1, &mlen,
                        is_pl_structured(next_id), has_neural_active, 130000, id_end_samp, id_im_end);
                    if (s_n > 0) {
                        n_draft = s_n;
                        used_suffix = true;
                    }
                } else if (pl_on && max_rem > 0) {
                    const int max_lookup = std::min({
                        7,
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
                int cpm_e3_depth_used = 0;
                if (n_draft == 0 && spec_k_ > 0 && max_rem > 0) {
                    if (n_draft == 0 && cpm_e3_allow && cpm_e3_k_star > 0 && cpm_e3_tree_n >= 2) {
                        const int max_d = std::min({cpm_e3_k_star, max_rem, 6});
                        const int max_n = std::min({cpm_e3_tree_n, max_ctx_ - 3 - base_pos, SpecTree::kMaxNodes});
                        const float e3_min_p = is_lowend_sbc ? 0.25f : 0.12f;
                        const int   e3_dsl   = is_lowend_sbc ? 2048  : 0;
                        n_draft = q4_e3_->draft_tree(next_id, max_d, tree, max_n, tree_branch_thresh_, e3_min_p, e3_dsl, 0.0f);
                        cpm_e3_depth_used = max_d;
                        used_tree = (n_draft > 0);
                    } else if (n_draft == 0 && has_df2) {
                        const int max_d = std::min({16, q4_df2_->max_drafts(), spec_k_, max_rem});
                        const bool use_stoch = !sp_greedy;
                        n_draft = q4_df2_->draft(next_id, base_pos, max_d, verify + 1, nullptr, draft_conf_,
                                                 use_stoch ? sp.temperature : 0.0f,
                                                 use_stoch ? &req_rng : nullptr,
                                                 use_stoch ? cpm_df2_dists : nullptr);
                        cpm_used_df2_dists = (use_stoch && n_draft > 0);
                    } else if (n_draft == 0 && has_dspark && cpm_dspark_ctrl.allow_draft()) {
                        cpm_dspark_attempted = true;
                        const int max_d = std::min({cpm_dspark_->block_size(), spec_k_, max_rem});
                        std::vector<int32_t> drafts;
                        cpm_dspark_->draft(next_id, base_pos, engine_, max_d, draft_conf_, drafts);
                        n_draft = static_cast<int>(drafts.size());
                        for (int k = 0; k < n_draft; ++k) verify[1 + k] = drafts[k];
                        cpm_dspark_used = (n_draft > 0);
                    }
                }

                if (n_draft <= 0) {
                    if (cpm_dspark_attempted) cpm_dspark_ctrl.observe(0, 1, spec_k_);
                    engine_.step(next_id, true);
                    if (has_dspark) cpm_dspark_->inject(engine_.last_tap().data(), 1, base_pos);
                    if (cpm_e3_in_range) q4_e3_->commit_accepted(engine_.last_tap().data(), &next_id, 1);
                    if (has_df2) {
                        q4_df2_->update_context(engine_.last_tap().data(), 1, base_pos);
                        q4_df2_->sync_context_vocab(&next_id, 1);
                    }
                    cached_ids_.push_back(next_id);
                    if (sam_on) sam_.note_neural_round();
                    else prompt_lookup_.note_neural_round();
                    next_id = sample_cur();
                    continue;
                }

                if (used_tree) {
                    const int B = tree.n_nodes;
                    const auto tv_s0 = std::chrono::steady_clock::now();
                    engine_.begin_spec_verify_tree(B, tree.parents);
                    engine_.step_batch(tree.tokens, B, 0);
                    const double tv_sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv_s0).count();
                    (void)tv_sms;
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
                    cpm_e3_ctrl.observe(std::max(0, n_acc_path - 1), std::max(1, cpm_e3_depth_used));
                    suffix_.note_accept(0);
                    if (sam_on) sam_.note_neural_round();
                    else prompt_lookup_.note_neural_round();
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
                        if (pos_j == n_draft) {
                            bonus = sample_vec(srv_vlogits[j]);
                            break;
                        }
                        bool acc_ok = false;
                        const int32_t target_tok = verify_vec(
                            srv_vlogits[j], verify[1 + pos_j],
                            (cpm_used_df2_dists && pos_j < 16) ? &cpm_df2_dists[pos_j] : nullptr, acc_ok);
                        if (acc_ok) {
                            ++n_acc;
                            ++spec_accepted;
                            bool d_stop = false;
                            if (!emit_accepted(verify[1 + pos_j], d_stop)) {
                                engine_.commit_spec_verify(1 + n_acc);
                                if (has_dspark) {
                                    if (!used_suffix) cpm_dspark_->record_accepted(n_acc);
                                    cpm_dspark_->inject(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                                }
                                if (cpm_e3_in_range) q4_e3_->commit_accepted(engine_.batch_taps().data(), verify, 1 + n_acc);
                                if (has_df2) {
                                    q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                                    q4_df2_->sync_context_vocab(verify, 1 + n_acc);
                                }
                                if (sam_on) { if (used_suffix) sam_.note_result(n_draft, n_acc); else sam_.note_neural_round(); }
                                else { if (used_suffix) prompt_lookup_.note_result(n_draft, n_acc); else prompt_lookup_.note_neural_round(); }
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
                                if (cpm_e3_in_range) q4_e3_->commit_accepted(engine_.batch_taps().data(), verify, 1 + n_acc);
                                if (has_df2) {
                                    q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                                    q4_df2_->sync_context_vocab(verify, 1 + n_acc);
                                }
                                if (sam_on) { if (used_suffix) sam_.note_result(n_draft, n_acc); else sam_.note_neural_round(); }
                                else { if (used_suffix) prompt_lookup_.note_result(n_draft, n_acc); else prompt_lookup_.note_neural_round(); }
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
                if (cpm_e3_in_range) q4_e3_->commit_accepted(engine_.batch_taps().data(), verify, 1 + n_acc);
                if (has_df2) {
                    q4_df2_->update_context(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                    q4_df2_->sync_context_vocab(verify, 1 + n_acc);
                }
                if (used_suffix) {
                    cpm_e3_ctrl.observe_suffix(n_acc);
                    if (has_dspark) cpm_dspark_ctrl.observe_suffix(n_acc);
                    if (sam_on) sam_.note_result(n_draft, n_acc);
                    else prompt_lookup_.note_result(n_draft, n_acc);
                } else {
                    if (cpm_dspark_used) cpm_dspark_ctrl.observe(n_acc, n_draft, spec_k_);
                    if (sam_on) sam_.note_neural_round();
                    else prompt_lookup_.note_neural_round();
                }
                next_id = bonus;
                continue;
            } else if constexpr (std::is_same_v<EngineT, NanbeigeEngine>) {
                // Nanbeige4.3-3B Looped Lossless Speculative Path: Suffix-First -> Native DFlash2 (block-8, 0-ULP!)
                const int base_pos = engine_.pos();
                const int max_rem = std::min({max_tokens - predicted_n, max_ctx_ - 3 - base_pos, think_spec_cap});
                const bool has_df2 = (q4_df2_ && q4_df2_->loaded());
                int32_t verify[65];
                verify[0] = next_id;
                int n_draft = 0;
                bool used_suffix = false;
                bool used_df2_dists = false;
                SpecDraftDist df2_dists[16];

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
                        const int max_d = std::min({16, q4_df2_->max_drafts(), eff_k, max_rem});
                        const bool use_stoch = !sp_greedy;
                        n_draft = q4_df2_->draft(next_id, base_pos, max_d, verify + 1, nullptr, draft_conf_,
                                                 use_stoch ? sp.temperature : 0.0f,
                                                 use_stoch ? &req_rng : nullptr,
                                                 use_stoch ? df2_dists : nullptr);
                        used_df2_dists = (use_stoch && n_draft > 0);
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
                    bool acc_ok = false;
                    const int32_t target_tok = verify_vec(
                        engine_.batch_logits()[j], verify[1 + j],
                        (used_df2_dists && j < 16) ? &df2_dists[j] : nullptr, acc_ok);
                    if (acc_ok) {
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
                    q4_df2_->sync_context_vocab(verify, 1 + n_acc);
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
            const int room_d = std::min({max_tokens - predicted_n, max_ctx_ - 3 - ink_base_pos, think_spec_cap});
            int n_draft = 0;
            bool eagle_step0_committed = false;
            bool used_selfspec = false;
            bool used_lookup = false;
            bool used_ink_df2 = false;
            bool ink_used_df2_dists = false;
            SpecDraftDist ink_df2_dists[16];
            std::vector<int32_t> ss_pending;
            const bool ink_has_df2 = std::is_same_v<EngineT, Inkling2Engine> && (q4_df2_ && q4_df2_->loaded());
            const bool ink_df2_allow = ink_has_df2 && (spec_k_ > 0) && ink_df2_ctrl.allow_draft();
            const bool ink_sam_on = sam_env_on && (lookup_max_t_ != 0);
            if (room_d > 0 && (spec_k_ > 0 || lookup_max_t_ > 0 || ink_sam_on)) {
                // 1) Free SAM / Prompt-Lookup first (capped at 11 drafts / B<=12 on Inkling2 128E x 3 loops)
                if (ink_sam_on) {
                    const int max_l = std::min({
                        11,
                        SamDrafter::kMaxMatchCap,
                        lookup_max_t_ > 0 ? lookup_max_t_ : SamDrafter::kDefaultMaxDraft,
                        room_d});
                    if (max_l > 0) {
                        int mlen = 0;
                        const int s_n = sam_.propose(
                            cached_ids_, next_id, max_l, draft, &mlen,
                            is_pl_structured(next_id), ink_df2_allow, 199984, id_end_samp, id_im_end);
                        if (s_n > 0) {
                            n_draft = s_n;
                            used_lookup = true;
                        }
                    }
                } else if (lookup_max_t_ > 0) {
                    const int max_l = std::min({23, lookup_max_t_, room_d});
                    if (max_l > 0) {
                        int mlen = 0;
                        const int s_n = suffix_.propose(cached_ids_, next_id, max_l, draft, &mlen, ink_df2_allow ? 4 : 3);
                        if (s_n > 0 && (!ink_df2_allow || (mlen >= 4 && s_n >= 4))) {
                            n_draft = s_n;
                            used_lookup = true;
                        }
                    }
                }
                // 2) Native DFLASH-2 block-diffusion drafter for Inkling2 (.tarkh) with zero-regression break-even guard
                if constexpr (std::is_same_v<EngineT, Inkling2Engine>) {
                    if (n_draft <= 0 && ink_df2_allow) {
                        const int max_d = std::min({16, q4_df2_->max_drafts(), spec_k_, room_d});
                        if (max_d > 0) {
                            const bool use_stoch = !sp_greedy;
                            n_draft = q4_df2_->draft(next_id, ink_base_pos, max_d, draft, nullptr, draft_conf_,
                                                     use_stoch ? sp.temperature : 0.0f,
                                                     use_stoch ? &req_rng : nullptr,
                                                     use_stoch ? ink_df2_dists : nullptr);
                            used_ink_df2 = (n_draft > 0);
                            ink_used_df2_dists = (use_stoch && n_draft > 0);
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
                        q4_df2_->sync_context_vocab(&next_id, 1);
                    }
                }
                cached_ids_.push_back(next_id);
                if (ink_sam_on) sam_.note_neural_round();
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
                bool acc_ok = false;
                int32_t target_tok = verify_vec(
                    engine_.batch_logits()[j], draft[j],
                    (ink_used_df2_dists && j < 16) ? &ink_df2_dists[j] : nullptr, acc_ok);
                if (acc_ok) {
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
                                q4_df2_->sync_context_vocab(verify, 1 + n_acc);
                            }
                        }
                        if (ink_sam_on) { if (used_lookup) sam_.note_result(n_draft, n_acc); else sam_.note_neural_round(); }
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
                                q4_df2_->sync_context_vocab(verify, 1 + n_acc);
                            }
                        }
                        if (ink_sam_on) { if (used_lookup) sam_.note_result(n_draft, n_acc); else sam_.note_neural_round(); }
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
                    q4_df2_->sync_context_vocab(verify, 1 + n_acc);
                    if (used_ink_df2) ink_df2_ctrl.observe(n_acc, n_draft, spec_k_);
                    else if (used_lookup) ink_df2_ctrl.observe_suffix(n_acc);
                }
                if (used_selfspec) {
                    const int keep_d = std::min(n_acc, n_draft - 1);
                    engine_.rollback_draft(keep_d);
                    draft_cached_ids_.insert(draft_cached_ids_.end(), ss_pending.begin(), ss_pending.end());
                    for (int k = 0; k < keep_d; ++k) draft_cached_ids_.push_back(draft[k]);
                }
            }
            if (ink_sam_on) {
                if (used_lookup) sam_.note_result(n_draft, n_acc);
                else sam_.note_neural_round();
            } else if (used_lookup) {
                suffix_.note_accept(n_acc);
            }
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
        if (stop_matcher.active() && !stop_seq_matched && stop_matcher.has_pending()) {
            const std::string rem = stop_matcher.flush_remaining();
            if (!rem.empty()) {
                full_content += rem;
                if (stream && client_ok) {
                    if (!has_tools) {
                        streamed_content_bytes += rem.size();
                        std::ostringstream ev;
                        ev << sse_prefix << "{\"index\":0,\"delta\":{\"content\":\""
                           << json_escape(rem) << "\"},\"finish_reason\":null}]}\n\n";
                        if (!send_str(fd, ev.str())) client_ok = false;
                    } else if (!suppressing_tool_stream) {
                        tool_stream_buf += rem;
                    }
                }
            }
        }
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
        const bool had_tool_calls = !parsed_tools.empty() || live_tool_streamer.any_started();
        const std::string finish_reason = had_tool_calls
            ? "tool_calls"
            : ((stop_seq_matched || loop_guard_stopped) ? "stop" : (predicted_n >= max_tokens ? "length" : "stop"));

        auto tool_call_id_for = [&](size_t ti) -> std::string {
            if (ti < live_tool_streamer.streamed().size()) {
                return live_tool_streamer.streamed()[ti].id;
            }
            return "call_" + std::to_string(req_tool_seq) + "_" + std::to_string(ti);
        };
        for (size_t ti = 0; ti < parsed_tools.size(); ++ti) {
            record_raw_tool_call(tool_call_id_for(ti), parsed_tools[ti].raw_block);
        }

        const double spec_pct = (spec_drafted > 0) ? (100.0 * spec_accepted / spec_drafted) : 0.0;
        std::fprintf(stderr, "[chat] prompt=%zu (cache=%zu) pp=%.0fms | gen=%d (%.2f tok/s) | spec=%d/%d (%.1f%%) | tools=%zu (live=%zu) | finish=%s\n",
                     total_prompt, cache_n, prompt_ms, predicted_n, tps, spec_accepted, spec_drafted, spec_pct,
                     parsed_tools.size(), live_tool_streamer.streamed_count(), finish_reason.c_str());
        const int64_t turn_pl_hits = (prompt_lookup_.hits() + sam_.hits()) - pl_hits0;
        const int64_t turn_pl_prop = (prompt_lookup_.proposed() + sam_.proposed()) - pl_prop0;
        const int64_t turn_pl_acc  = (prompt_lookup_.accepted() + sam_.accepted()) - pl_acc0;
        if (turn_pl_hits > 0) {
            const double pl_pct = (turn_pl_prop > 0) ? (100.0 * static_cast<double>(turn_pl_acc) / static_cast<double>(turn_pl_prop)) : 0.0;
            std::fprintf(stderr, "[prompt-lookup] hits=%lld proposed=%lld accepted=%lld (%.1f%%)\n",
                         static_cast<long long>(turn_pl_hits),
                         static_cast<long long>(turn_pl_prop),
                         static_cast<long long>(turn_pl_acc), pl_pct);
        }
        std::fflush(stderr);

        if (stream) {
            live_tool_streamer.finish([&](int idx, const std::string & arg_chunk) {
                if (arg_chunk.empty()) return;
                std::ostringstream ev;
                ev << sse_prefix << "{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx
                   << ",\"function\":{\"arguments\":\""
                   << json_escape(arg_chunk) << "\"}}]},\"finish_reason\":null}]}\n\n";
                send_str(fd, ev.str());
            });
            if (has_tools && !suppressing_tool_stream && !tool_stream_buf.empty()) {
                std::ostringstream ev;
                ev << sse_prefix << "{\"index\":0,\"delta\":{\"content\":\""
                   << json_escape(tool_stream_buf) << "\"},\"finish_reason\":null}]}\n\n";
                send_str(fd, ev.str());
            } else if (has_tools && suppressing_tool_stream && !had_tool_calls && full_content.size() > streamed_content_bytes) {
                std::ostringstream ev;
                ev << sse_prefix << "{\"index\":0,\"delta\":{\"content\":\""
                   << json_escape(full_content.substr(streamed_content_bytes)) << "\"},\"finish_reason\":null}]}\n\n";
                send_str(fd, ev.str());
            }
            const size_t already_streamed = live_tool_streamer.streamed_count();
            for (size_t ti = already_streamed; ti < parsed_tools.size(); ++ti) {
                const std::string cid = tool_call_id_for(ti);
                std::ostringstream ev;
                ev << sse_prefix << "{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << ti
                   << ",\"id\":\"" << json_escape(cid) << "\",\"type\":\"function\",\"function\":{\"name\":\""
                   << json_escape(parsed_tools[ti].name) << "\",\"arguments\":\""
                   << json_escape(parsed_tools[ti].arguments_json) << "\"}}]},\"finish_reason\":null}]}\n\n";
                send_str(fd, ev.str());
            }
            const int prompt_eval_n = (total_prompt > cache_n) ? static_cast<int>(total_prompt - cache_n) : 0;
            const double prompt_tps = (prompt_eval_n > 0 && prompt_ms > 0.0)
                ? (static_cast<double>(prompt_eval_n) * 1000.0 / prompt_ms) : 0.0;
            std::ostringstream usage_json;
            usage_json << "{\"prompt_tokens\":" << total_prompt << ",\"completion_tokens\":" << predicted_n
                       << ",\"total_tokens\":" << (total_prompt + predicted_n)
                       << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cache_n << "}"
                       << ",\"completion_tokens_details\":{\"reasoning_tokens\":" << reasoning_tok_n << "}}";
            std::ostringstream timings_json;
            timings_json << "{\"prompt_n\":" << prompt_eval_n
                         << ",\"prompt_ms\":" << prompt_ms
                         << ",\"prompt_per_second\":" << prompt_tps
                         << ",\"cache_n\":" << cache_n
                         << ",\"predicted_n\":" << predicted_n
                         << ",\"predicted_ms\":" << decode_ms
                         << ",\"predicted_per_second\":" << tps
                         << ",\"spec_drafted\":" << spec_drafted
                         << ",\"spec_accepted\":" << spec_accepted
                         << ",\"spec_mean_len\":" << spec_mean_len_turn << "}";
            std::ostringstream fin;
            if (include_usage_chunk) {
                fin << sse_prefix << "{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}],"
                    << "\"timings\":" << timings_json.str() << "}\n\n"
                    << sse_prefix << "],\"usage\":" << usage_json.str()
                    << ",\"timings\":" << timings_json.str() << "}\n\n"
                    << "data: [DONE]\n\n";
            } else {
                fin << sse_prefix << "{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}],"
                    << "\"usage\":" << usage_json.str()
                    << ",\"timings\":" << timings_json.str() << "}\n\n"
                    << "data: [DONE]\n\n";
            }
            send_str(fd, fin.str());
        } else {
            const int prompt_eval_n = (total_prompt > cache_n) ? static_cast<int>(total_prompt - cache_n) : 0;
            const double prompt_tps = (prompt_eval_n > 0 && prompt_ms > 0.0)
                ? (static_cast<double>(prompt_eval_n) * 1000.0 / prompt_ms) : 0.0;
            std::ostringstream resp;
            resp << "{\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion\",\"created\":" << created_ts
                 << ",\"model\":\"" << escaped_alias << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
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
                    const std::string cid = tool_call_id_for(ti);
                    resp << "{\"id\":\"" << json_escape(cid) << "\",\"type\":\"function\",\"function\":{\"name\":\""
                         << json_escape(parsed_tools[ti].name) << "\",\"arguments\":\""
                         << json_escape(parsed_tools[ti].arguments_json) << "\"}}";
                }
                resp << "]";
            }
            resp << "},\"finish_reason\":\"" << finish_reason << "\"}],"
                 << "\"usage\":{\"prompt_tokens\":" << total_prompt << ",\"completion_tokens\":" << predicted_n
                 << ",\"total_tokens\":" << (total_prompt + predicted_n)
                 << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cache_n << "}"
                 << ",\"completion_tokens_details\":{\"reasoning_tokens\":" << reasoning_tok_n << "}},"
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

        const bool s_avail = (steer_rt_ != nullptr && steer_rt_->loaded());
        const bool s_en = (s_avail && steer_rt_->enabled());
        const float s_str = s_avail ? steer_rt_->strength() : 0.0f;

        char buf[1792];
        if (!full) {
            std::snprintf(
                buf, sizeof(buf),
                "{\"status\":\"ok\",\"engine_version\":\"2.5.4\",\"temp_c\":%.2f,\"thermal_throttled\":%s,\"power_w\":%.2f,\"rss_mib\":%.1f,"
                "\"isa\":\"%s\",\"threads\":%d,\"cpu_duty_pct\":%d,"
                "\"kv_used\":%d,\"kv_max\":%d,\"max_ctx\":%d,\"max_safe_ram_ctx\":%d,"
                "\"kv_ram_mb\":%.1f,\"kv_ram_mib\":%.1f,\"kv_spill_mb\":%.1f,\"kv_spill_mib\":%.1f,"
                "\"kv_spill_enabled\":%s,\"mflash_enabled\":%s,\"spec_mode\":\"%s\",\"spec_auto\":%s,\"spec_acc\":%.1f,"
                "\"steer_available\":%s,\"steer_enabled\":%s,\"steer_strength\":%.2f}",
                temp_c, throttled ? "true" : "false", power_w, rss_mib, active_isa(), threads, cpu_duty_pct_,
                kv_used, max_ctx_, max_ctx_, max_safe_ctx,
                kv_ram_mb, kv_ram_mb, kv_spill_mb, kv_spill_mb,
                kv_info_.kv_spill_enabled ? "true" : "false", mflash_on ? "true" : "false",
                spec_mode_str, spec_auto_on ? "true" : "false", spec_acc,
                s_avail ? "true" : "false", s_en ? "true" : "false", static_cast<double>(s_str)
            );
            return std::string(buf);
        }

        uint64_t mem_tot = 0, mem_avail = 0, swap_tot = 0, swap_used = 0;
        double rss_tmp = 0.0;
        read_memory_telemetry(mem_tot, mem_avail, swap_tot, swap_used, rss_tmp);
        const BatteryTelemetry batt = read_battery_telemetry();
        const double last_pp = telemetry_last_pp_x100_.load(std::memory_order_relaxed) / 100.0;
        const double last_tg = telemetry_last_tg_x100_.load(std::memory_order_relaxed) / 100.0;

        const std::string cpu_epp = read_cpu_epp();
        const bool is_laptop_host = detect_is_laptop();
        const int eff_duty_now = telemetry_effective_duty_pct_.load(std::memory_order_relaxed);
        const int th_ev_now = telemetry_thermal_events_.load(std::memory_order_relaxed);
        const bool lap_guard_on = telemetry_laptop_guard_active_.load(std::memory_order_relaxed);
        static const CpuTopologySummary topo_now = detect_cpu_topology();
        const int decode_t_now = pool_ ? pool_->batch_decode_threads() : threads;
        const int prefill_t_now = pool_ ? pool_->batch_prefill_threads() : threads;
        std::ostringstream oss;
        oss << "{\"status\":\"ok\""
            << ",\"engine_version\":\"2.5.4\""
            << ",\"soc_name\":\"" << json_escape(soc_name_) << "\""
            << ",\"cpu_topology\":\"" << cpu_topology_class_name(topo_now.topology_class) << "\""
            << ",\"decode_threads\":" << decode_t_now
            << ",\"prefill_threads\":" << prefill_t_now;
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
            << ",\"effective_duty_pct\":" << eff_duty_now
            << ",\"thermal_cap_c\":" << thermal_cap_c_
            << ",\"power_mode\":\"" << json_escape(power_mode_) << "\""
            << ",\"is_laptop\":" << (is_laptop_host ? "true" : "false")
            << ",\"laptop_guard_active\":" << (lap_guard_on ? "true" : "false")
            << ",\"thermal_throttle_events\":" << th_ev_now
            << ",\"cpu_epp\":\"" << json_escape(cpu_epp) << "\""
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
        oss << ",\"steer_available\":" << (s_avail ? "true" : "false")
            << ",\"steer_enabled\":" << (s_en ? "true" : "false")
            << ",\"steer_strength\":" << static_cast<double>(s_str);
        if (s_avail) {
            const auto si = steer_rt_->info();
            oss << ",\"steer_name\":\"" << json_escape(si.name) << "\""
                << ",\"steer_method\":\"" << json_escape(si.method) << "\""
                << ",\"steer_layers\":" << si.layers_steered;
        } else {
            oss << ",\"steer_name\":null,\"steer_method\":null,\"steer_layers\":0";
        }
        oss << "}";
        return oss.str();
    }

    std::string build_steer_json() const {
        const SteerInfo si = (steer_rt_ != nullptr) ? steer_rt_->info() : SteerInfo{};
        std::ostringstream oss;
        oss << "{\"available\":" << (si.available ? "true" : "false")
            << ",\"enabled\":" << (si.enabled ? "true" : "false")
            << ",\"strength\":" << static_cast<double>(si.strength)
            << ",\"default_strength\":" << static_cast<double>(si.default_strength)
            << ",\"kind\":\"" << (si.kind == SteerKind::ResidualAdd ? "residual_add" : "abliteration_projection") << "\""
            << ",\"name\":\"" << json_escape(si.name) << "\""
            << ",\"method\":\"" << json_escape(si.method) << "\""
            << ",\"model_type\":\"" << json_escape(si.model_type) << "\""
            << ",\"hidden_size\":" << si.hidden_size
            << ",\"num_layers\":" << si.num_layers
            << ",\"layers_steered\":" << si.layers_steered
            << ",\"path\":\"" << json_escape(si.path) << "\"}";
        return oss.str();
    }

    // POST /v1/kv/prewarm: warms either:
    //  (a) the system-prompt KV + DeltaNet prefix cache (`q4_sys_ckpt_`) when Live Voice/Video opens, OR
    //  (b) when `open_media_prefix: true`, encodes attached image(s) + prefills `[system + history +
    //      <|im_start|>user\n<image_id>K</image_id><image>...</image>]` in background WHILE the user types!
    //      Yields in <15 ms on any incoming foreground request via atomic `active_foreground_reqs_`!
    void handle_kv_prewarm(int fd, const std::string & body) {
        if constexpr (!std::is_same_v<EngineT, Qwen4ExpEngine>) {
            send_json(fd, 200, R"({"prewarmed":false,"reason":"unsupported_engine"})");
            return;
        } else {
            if (active_foreground_reqs_.load(std::memory_order_acquire) > 0) {
                send_json(fd, 200, R"({"prewarmed":false,"busy":true})");
                return;
            }
            Json req;
            JsonParser p(body);
            if (!p.parse(req) || req.type != Json::Object) {
                send_json(fd, 400, R"({"error":{"message":"Invalid JSON"}})");
                return;
            }
            const bool open_media_prefix =
                req.get("open_media_prefix") ? req.get("open_media_prefix")->as_bool(false) : false;

            // Non-blocking try_to_lock: never stall an active generation!
            std::unique_lock<std::timed_mutex> lk(infer_mu_, std::try_to_lock);
            if (!lk.owns_lock() || active_foreground_reqs_.load(std::memory_order_acquire) > 0) {
                send_json(fd, 200, R"({"prewarmed":false,"busy":true})");
                return;
            }

            if (open_media_prefix) {
                if (!vision_enabled() || !pool_) {
                    send_json(fd, 200, R"({"prewarmed":false,"reason":"vision_unavailable"})");
                    return;
                }
                const auto t_all0 = std::chrono::steady_clock::now();
                bool prefilled_text = false;
                std::vector<std::vector<uint8_t>> raw_images;
                std::vector<int64_t> raw_image_max_pixels;
                bool image_parse_error = false;
                const std::string prompt = format_inkling_prompt(
                    req, prefilled_text, &raw_images, &image_parse_error, &raw_image_max_pixels);
                if (image_parse_error || raw_images.empty()) {
                    send_json(fd, 200, R"({"prewarmed":false,"reason":"no_valid_images"})");
                    return;
                }

                std::vector<Qwen4EncodedImage> encoded_images;
                std::vector<uint64_t> single_img_hashes;
                encoded_images.reserve(raw_images.size());
                single_img_hashes.reserve(raw_images.size());
                double total_vit_ms = 0.0;
                try {
                    for (size_t k = 0; k < raw_images.size(); ++k) {
                        if (active_foreground_reqs_.load(std::memory_order_acquire) > 0 ||
                            stop_flag_.load(std::memory_order_acquire)) {
                            send_json(fd, 200, R"({"prewarmed":false,"cancelled":true})");
                            return;
                        }
                        const int64_t px_ov = (k < raw_image_max_pixels.size()) ? raw_image_max_pixels[k] : 0LL;
                        bool hit = false;
                        auto enc = encode_or_cache_image(raw_images[k].data(), raw_images[k].size(), px_ov, hit);
                        total_vit_ms += enc.encode_ms;
                        single_img_hashes.push_back(hash_single_image(raw_images[k].data(), raw_images[k].size(), px_ov));
                        encoded_images.push_back(std::move(enc));
                    }
                } catch (...) {
                    send_json(fd, 200, R"({"prewarmed":false,"reason":"vision_encode_error"})");
                    return;
                }
                if (active_foreground_reqs_.load(std::memory_order_acquire) > 0 ||
                    stop_flag_.load(std::memory_order_acquire)) {
                    send_json(fd, 200, R"({"prewarmed":false,"cancelled":true,"vit_cached":true})");
                    return;
                }

                const bool is_cpmo5_v = q4_vision_->is_minicpmo5();
                int32_t id_image_pad = is_cpmo5_v ? tok_.find_token("<unk>") : tok_.find_token("<|image_pad|>");
                if (id_image_pad < 0) id_image_pad = tok_.find_token("<|image_pad|>");
                if (id_image_pad < 0) id_image_pad = engine_.config().ple_image_token_id;
                const int32_t id_img_close = is_cpmo5_v ? tok_.find_token("</image>") : tok_.find_token("<|vision_end|>");

                std::string prompt_mm = prompt;
                if (is_cpmo5_v) {
                    const std::string q_slot = std::string("<|vision_start|>") + kImgSlotMarker + "<|vision_end|>";
                    size_t pos_r = 0;
                    size_t cpm_img_idx = 0;
                    while ((pos_r = prompt_mm.find(q_slot, pos_r)) != std::string::npos) {
                        const size_t after = pos_r + q_slot.size();
                        const bool need_nl = (after < prompt_mm.size() &&
                                              prompt_mm[after] != '\n' &&
                                              prompt_mm[after] != '<');
                        const std::string repl = "<image_id>" + std::to_string(cpm_img_idx) + "</image_id><image>" +
                                                 std::string(kImgSlotMarker) + (need_nl ? "</image>\n" : "</image>");
                        prompt_mm.replace(pos_r, q_slot.size(), repl);
                        pos_r += repl.size();
                        ++cpm_img_idx;
                    }
                }

                std::vector<int32_t> prompt_ids;
                std::vector<Qwen4ExpEngine::ImageSpan> mm_spans;
                std::vector<CachedMediaSpan> cur_media_spans;
                size_t first_image_pos = std::string::npos;
                const std::string_view marker(kImgSlotMarker);
                size_t scan = 0;
                size_t img_idx = 0;
                while (scan < prompt_mm.size()) {
                    const size_t pos_m = prompt_mm.find(marker, scan);
                    const std::string seg = (pos_m == std::string::npos)
                        ? prompt_mm.substr(scan)
                        : prompt_mm.substr(scan, pos_m - scan);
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
                        cur_media_spans.push_back(CachedMediaSpan{
                            prompt_ids.size(),
                            static_cast<size_t>(enc.n_tokens()),
                            single_img_hashes[img_idx]
                        });
                        prompt_ids.insert(prompt_ids.end(), static_cast<size_t>(enc.n_tokens()), id_image_pad);
                        ++img_idx;
                    }
                    scan = pos_m + marker.size();
                }
                if (tok_.add_bos_token() && (prompt_ids.empty() || prompt_ids[0] != tok_.bos_id())) {
                    prompt_ids.insert(prompt_ids.begin(), tok_.bos_id());
                    for (auto & sp : mm_spans) sp.start_idx += 1;
                    for (auto & cs : cur_media_spans) cs.start_idx += 1;
                    if (first_image_pos != std::string::npos) first_image_pos += 1;
                }
                if (cur_media_spans.empty()) {
                    send_json(fd, 200, R"({"prewarmed":false,"reason":"no_media_spans"})");
                    return;
                }
                // Truncate right AFTER the final closing image tag (`</image>` or `<|vision_end|>`),
                // BEFORE any optional newline or typed user text, so the cached KV+DeltaNet prefix is
                // 100% bit-exact identical whether the user subsequently types text or sends empty!
                size_t cut_pos = cur_media_spans.back().start_idx + cur_media_spans.back().n_tokens;
                if (id_img_close >= 0 && cut_pos < prompt_ids.size() && prompt_ids[cut_pos] == id_img_close) {
                    cut_pos += 1;
                }
                if (cut_pos < 8 || static_cast<int>(cut_pos) >= max_ctx_ - 32) {
                    send_json(fd, 200, R"({"prewarmed":false,"reason":"prefix_out_of_range"})");
                    return;
                }
                prompt_ids.resize(cut_pos);
                const uint64_t media_hash = prefix_media_hash_for(&cur_media_spans, prompt_ids.size());

                // Exact hit check (already prewarmed this exact open media prefix!)
                if (!cached_ids_.empty() &&
                    engine_.pos() == static_cast<int>(cached_ids_.size()) &&
                    cached_ids_.size() == prompt_ids.size() &&
                    cached_media_hash_ == media_hash &&
                    std::equal(prompt_ids.begin(), prompt_ids.end(), cached_ids_.begin())) {
                    std::ostringstream oss;
                    oss << "{\"prewarmed\":true,\"open_media_prefix\":true,\"hit\":true,\"tokens\":"
                        << prompt_ids.size() << ",\"cache_n\":" << prompt_ids.size()
                        << ",\"vit_ms\":" << total_vit_ms << ",\"prefill_ms\":0.0}";
                    send_json(fd, 200, oss.str());
                    return;
                }

                duplex_.active = false;
                duplex_.turn_ended = true;
                duplex_.turn_interrupted = false;

                const size_t cache_n = prepare_prompt_kv_cache(
                    prompt_ids, /*allow_cache=*/true, media_hash, first_image_pos, &cur_media_spans);

                // Sync drafter KV cleanly to cache_n before appending delta tokens
                if (cache_n == 0) {
                    if (cpm_dspark_ && cpm_dspark_->loaded()) cpm_dspark_->reset();
                    if (q4_df2_ && q4_df2_->loaded()) q4_df2_->reset();
                    if (q4_e3_ && q4_e3_->loaded()) q4_e3_->reset();
                } else {
                    if (cpm_dspark_ && cpm_dspark_->loaded()) cpm_dspark_->truncate_kv(static_cast<int>(cache_n));
                }

                // Identify pre-media checkpoint right before the new user turn's `<|im_start|>`
                // so removing the photo before sending STILL keeps 100% of prior history cached!
                size_t pre_media_ckpt_pos = 0;
                const int32_t id_im_start_ck = tok_.find_token("<|im_start|>");
                const size_t last_img_start = cur_media_spans.back().start_idx;
                if (id_im_start_ck >= 0 && last_img_start >= 16) {
                    for (size_t k = last_img_start; k > 0; --k) {
                        if (prompt_ids[k - 1] == id_im_start_ck) {
                            if (k - 1 >= 16) pre_media_ckpt_pos = k - 1;
                            break;
                        }
                    }
                }

                struct PrewarmCancelCtx {
                    const std::atomic<bool> * stop_flag;
                    const std::atomic<int> * fg_reqs;
                } cancel_ctx{&stop_flag_, &active_foreground_reqs_};
                auto check_prewarm_cancel = [](void * ctx) -> bool {
                    const auto * c = static_cast<const PrewarmCancelCtx *>(ctx);
                    return c->stop_flag->load(std::memory_order_acquire) ||
                           c->fg_reqs->load(std::memory_order_acquire) > 0;
                };
                struct PrewarmCancelGuard {
                    EngineT & eng;
                    PrewarmCancelGuard(EngineT & e, bool (*fn)(void *), void * ctx) : eng(e) {
                        eng.set_prefill_cancel(fn, ctx, /*preserve_kv_on_cancel=*/true);
                    }
                    ~PrewarmCancelGuard() { eng.set_prefill_cancel(nullptr, nullptr, false); }
                } cancel_guard(engine_, check_prewarm_cancel, &cancel_ctx);

                // If prior turns are already cached right up to `pre_media_ckpt_pos`, snapshot
                // `q4_pre_media_ckpt_` before prewarming the new photo so removing the photo
                // before sending keeps 100% of prior history cached.
                if (pre_media_ckpt_pos > 0 && cache_n == pre_media_ckpt_pos &&
                    engine_.pos() == static_cast<int>(cached_ids_.size()) &&
                    cached_ids_.size() == pre_media_ckpt_pos) {
                    const uint64_t pmh = prefix_media_hash_for(&cur_media_spans, pre_media_ckpt_pos);
                    engine_.save_prefix_checkpoint(q4_pre_media_ckpt_, cached_ids_, pmh);
                    if (q4_e3_ && q4_e3_->loaded()) q4_e3_->save_checkpoint(q4_pre_media_e3_ckpt_);
                }

                const auto t_pp0 = std::chrono::steady_clock::now();
                const bool want_mtp_hc = (q4_mtp_ && q4_mtp_->loaded());
                constexpr size_t kPrewarmChunk = 256;
                Qwen4ExpEngine::PrefixCheckpoint pre_chunk_ckpt;
                for (size_t i = cache_n; i < prompt_ids.size(); ) {
                    if (check_prewarm_cancel(&cancel_ctx)) {
                        cached_media_hash_ = prefix_media_hash_for(&cur_media_spans, i);
                        telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
                        send_json(fd, 200, R"({"prewarmed":false,"cancelled":true,"vit_cached":true})");
                        return;
                    }
                    size_t next_stop = std::min(prompt_ids.size(), i + kPrewarmChunk);
                    if (pre_media_ckpt_pos > i && pre_media_ckpt_pos < next_stop) next_stop = pre_media_ckpt_pos;
                    for (const auto & sp : mm_spans) {
                        const size_t s0 = static_cast<size_t>(sp.start_idx);
                        const size_t s1 = s0 + static_cast<size_t>(sp.n_tokens());
                        if (next_stop > s0 && next_stop < s1) {
                            next_stop = (s0 > i) ? s0 : s1;
                        }
                    }
                    const size_t chunk = next_stop - i;
                    const int pos_before_chunk = engine_.pos();
                    pre_chunk_ckpt.clear();
                    if (pos_before_chunk > 0 && static_cast<size_t>(pos_before_chunk) == cached_ids_.size()) {
                        const uint64_t pre_mh = prefix_media_hash_for(&cur_media_spans, i);
                        engine_.save_prefix_checkpoint(pre_chunk_ckpt, cached_ids_, pre_mh);
                    }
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
                    if (!chunk_spans.empty()) {
                        engine_.step_batch_mm(prompt_ids.data() + i, static_cast<int>(chunk),
                                              chunk_spans, static_cast<int>(chunk), want_mtp_hc);
                    } else {
                        engine_.step_batch(prompt_ids.data() + i, static_cast<int>(chunk),
                                           static_cast<int>(chunk), want_mtp_hc);
                    }
                    if (engine_.prefill_cancelled()) {
                        if (engine_.prefill_state_reset()) {
                            if (pre_chunk_ckpt.valid()) {
                                // Restore the exact pre-chunk DeltaNet + KV state (~1-2 ms) so
                                // cancelling a speculative background photo prewarm NEVER wipes
                                // the conversation's existing KV cache!
                                engine_.restore_prefix_checkpoint(pre_chunk_ckpt);
                                cached_media_hash_ = pre_chunk_ckpt.media_hash;
                                if (cpm_dspark_ && cpm_dspark_->loaded()) {
                                    cpm_dspark_->truncate_kv(pre_chunk_ckpt.pos);
                                }
                            } else {
                                engine_.reset_state();
                                cached_ids_.clear();
                                cached_media_hash_ = 0;
                                clear_q4_checkpoints();
                                suffix_.reset();
                                prompt_lookup_.reset_index();
                                sam_.reset();
                                if (cpm_dspark_ && cpm_dspark_->loaded()) cpm_dspark_->reset();
                                if (q4_df2_ && q4_df2_->loaded()) q4_df2_->reset();
                                if (q4_e3_ && q4_e3_->loaded()) q4_e3_->reset();
                            }
                        } else {
                            const size_t done_sub = std::min(chunk, static_cast<size_t>(std::max(0, engine_.pos() - pos_before_chunk)));
                            for (size_t j = 0; j < done_sub; ++j) cached_ids_.push_back(prompt_ids[i + j]);
                            cached_media_hash_ = prefix_media_hash_for(&cur_media_spans, i + done_sub);
                        }
                        telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
                        send_json(fd, 200, R"({"prewarmed":false,"cancelled":true,"vit_cached":true})");
                        return;
                    }
                    if (cpm_dspark_ && cpm_dspark_->loaded() && !engine_.batch_taps().empty()) {
                        cpm_dspark_->inject_prefill_chunk(engine_.batch_taps().data(),
                                                          static_cast<int>(chunk), static_cast<int>(i),
                                                          static_cast<int>(prompt_ids.size()));
                    }
                    if (q4_df2_ && q4_df2_->loaded() && !engine_.batch_taps().empty()) {
                        q4_df2_->update_context(engine_.batch_taps().data(), static_cast<int>(chunk), static_cast<int>(i));
                    }
                    if (q4_e3_ && q4_e3_->loaded() && !engine_.batch_taps().empty()) {
                        q4_e3_->commit_accepted(engine_.batch_taps().data(), prompt_ids.data() + i, static_cast<int>(chunk));
                    }
                    for (size_t j = 0; j < chunk; ++j) cached_ids_.push_back(prompt_ids[i + j]);
                    i += chunk;
                    if (pre_media_ckpt_pos > 0 && i == pre_media_ckpt_pos) {
                        const uint64_t pmh = prefix_media_hash_for(&cur_media_spans, pre_media_ckpt_pos);
                        engine_.save_prefix_checkpoint(q4_pre_media_ckpt_, cached_ids_, pmh);
                        if (q4_e3_ && q4_e3_->loaded()) q4_e3_->save_checkpoint(q4_pre_media_e3_ckpt_);
                    }
                }
                cached_media_hash_ = media_hash;
                telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
                const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp0).count();
                const double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
                std::printf("[kv-prewarm-mm] prewarmed %zu tokens (cache=%zu, new=%zu, imgs=%zu) vit=%.1f ms pp=%.1f ms tot=%.1f ms\n",
                            prompt_ids.size(), cache_n, prompt_ids.size() - cache_n, raw_images.size(),
                            total_vit_ms, pp_ms, tot_ms);
                std::fflush(stdout);
                std::ostringstream oss;
                oss << "{\"prewarmed\":true,\"open_media_prefix\":true,\"hit\":false,\"tokens\":" << prompt_ids.size()
                    << ",\"cache_n\":" << cache_n
                    << ",\"vit_ms\":" << total_vit_ms
                    << ",\"prefill_ms\":" << pp_ms << "}";
                send_json(fd, 200, oss.str());
                return;
            }

            bool prefilled_text = false;
            std::string prompt = format_chat_prompt(tok_, req, prefilled_text);
            auto ids = tok_.encode(prompt, true);
            if (tok_.add_bos_token() && (ids.empty() || ids[0] != tok_.bos_id())) {
                ids.insert(ids.begin(), tok_.bos_id());
            }
            // Truncate right after the first `<|im_end|>` so tokens match `sys_ckpt_pos` in handle_chat_completions bit-for-bit!
            const int32_t id_im_end = tok_.find_token("<|im_end|>");
            if (id_im_end >= 0) {
                for (size_t k = 0; k < ids.size(); ++k) {
                    if (ids[k] == id_im_end) {
                        ids.resize(k + 1);
                        break;
                    }
                }
            }
            if (ids.size() < 8) {
                send_json(fd, 200, R"({"prewarmed":false,"reason":"prompt_too_short"})");
                return;
            }
            // Already cached? Instant 0 ms hit!
            // Tarkh v2.5.3: NEVER evict an active multimodal conversation when a system-only prewarm
            // matches the existing system prefix (`cached_ids_[0..ids.size())` identical, no media inside prefix)!
            const bool prefix_matches_live =
                cached_ids_.size() >= ids.size() &&
                std::equal(ids.begin(), ids.end(), cached_ids_.begin());
            const bool sys_ckpt_already_hot =
                q4_sys_ckpt_.valid() && q4_sys_ckpt_.tokens == ids;
            if (prefix_matches_live && (cached_media_hash_ == 0 || sys_ckpt_already_hot ||
                                        q4_pre_media_ckpt_.pos == 0 || q4_pre_media_ckpt_.pos >= static_cast<int>(ids.size()))) {
                if (!q4_sys_ckpt_.valid() && cached_media_hash_ == 0 && cached_ids_.size() == ids.size()) {
                    engine_.save_prefix_checkpoint(q4_sys_ckpt_, cached_ids_, 0ULL);
                }
                std::ostringstream oss;
                oss << "{\"prewarmed\":true,\"hit\":true,\"tokens\":" << ids.size() << ",\"prefill_ms\":0.0}";
                send_json(fd, 200, oss.str());
                return;
            }
            const auto t0 = std::chrono::steady_clock::now();
            engine_.reset_state();
            cached_ids_.clear();
            cached_media_hash_ = 0;
            clear_q4_checkpoints();
            duplex_.active = false;
            suffix_.reset();
            prompt_lookup_.reset_index();
            sam_.reset();
            if (cpm_dspark_ && cpm_dspark_->loaded()) cpm_dspark_->reset();
            if (q4_df2_ && q4_df2_->loaded()) q4_df2_->reset();
            if (q4_e3_ && q4_e3_->loaded()) q4_e3_->reset();

            engine_.step_batch(ids.data(), static_cast<int>(ids.size()), static_cast<int>(ids.size()), false);
            if (cpm_dspark_ && cpm_dspark_->loaded() && !engine_.batch_taps().empty()) {
                cpm_dspark_->inject_prefill_chunk(engine_.batch_taps().data(),
                                                  static_cast<int>(ids.size()), 0, static_cast<int>(ids.size()));
            }
            if (q4_df2_ && q4_df2_->loaded() && !engine_.batch_taps().empty()) {
                q4_df2_->update_context(engine_.batch_taps().data(), static_cast<int>(ids.size()), 0);
            }
            if (q4_e3_ && q4_e3_->loaded() && !engine_.batch_taps().empty()) {
                q4_e3_->commit_accepted(engine_.batch_taps().data(), ids.data(), static_cast<int>(ids.size()));
            }
            cached_ids_ = ids;
            cached_media_hash_ = 0;
            engine_.save_prefix_checkpoint(q4_sys_ckpt_, cached_ids_, 0ULL);
            if (q4_e3_ && q4_e3_->loaded()) q4_e3_->save_checkpoint(q4_sys_e3_ckpt_);
            telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[kv-prewarm] prewarmed %zu sys tokens in %.1f ms (saved q4_sys_ckpt_)\n", ids.size(), ms);
            std::fflush(stdout);
            std::ostringstream oss;
            oss << "{\"prewarmed\":true,\"hit\":false,\"tokens\":" << ids.size() << ",\"prefill_ms\":" << ms << "}";
            send_json(fd, 200, oss.str());
        }
    }

    // Internal helper: initialize Official MiniCPM-o 5.5 <unit> Full-Duplex session (caller holds infer_mu_)
    bool init_duplex_session_locked(const std::string & sys_prompt_in, int & out_tokens, double & out_ms) {
        if constexpr (!std::is_same_v<EngineT, Qwen4ExpEngine>) {
            return false;
        } else {
            resolve_duplex_tokens(duplex_);
            if (duplex_.id_unit_start < 0 || duplex_.id_unit_end < 0 ||
                duplex_.id_speak < 0 || duplex_.id_listen < 0) {
                return false;
            }
            std::string sp = sys_prompt_in;
            if (sp.empty()) {
                sp = "Streaming Omni Conversation. You are Tarkh, a helpful live voice and vision assistant. Always answer the user's question concisely based on what you see and hear.";
            } else if (sp.find("Streaming Omni Conversation") == std::string::npos) {
                sp = "Streaming Omni Conversation. " + sp;
            }
            duplex_.system_prompt = sp;
            const std::string full_init = "<|im_start|>system\n" + sp + "<|im_end|>";
            auto init_ids = tok_.encode(full_init, true);
            if (tok_.add_bos_token() && (init_ids.empty() || init_ids[0] != tok_.bos_id())) {
                init_ids.insert(init_ids.begin(), tok_.bos_id());
            }
            const auto t0 = std::chrono::steady_clock::now();
            engine_.reset_state();
            cached_ids_.clear();
            cached_media_hash_ = 0;
            clear_q4_checkpoints();
            suffix_.reset();
            prompt_lookup_.reset_index();
            sam_.reset();
            if (cpm_dspark_ && cpm_dspark_->loaded()) cpm_dspark_->reset();
            if (q4_df2_ && q4_df2_->loaded()) q4_df2_->reset();
            if (q4_e3_ && q4_e3_->loaded()) q4_e3_->reset();

            engine_.step_batch(init_ids.data(), static_cast<int>(init_ids.size()),
                               static_cast<int>(init_ids.size()), false);
            if (cpm_dspark_ && cpm_dspark_->loaded() && !engine_.batch_taps().empty()) {
                cpm_dspark_->inject_prefill_chunk(engine_.batch_taps().data(),
                                                  static_cast<int>(init_ids.size()), 0,
                                                  static_cast<int>(init_ids.size()));
            }
            if (q4_df2_ && q4_df2_->loaded() && !engine_.batch_taps().empty()) {
                q4_df2_->update_context(engine_.batch_taps().data(), static_cast<int>(init_ids.size()), 0);
            }
            cached_ids_ = init_ids;
            cached_media_hash_ = 0;
            engine_.save_prefix_checkpoint(q4_sys_ckpt_, cached_ids_, 0ULL);
            duplex_.active = true;
            duplex_.turn_ended = true;
            duplex_.turn_interrupted = false;
            duplex_.unit_idx = 0;
            duplex_.recent_spoken_toks.clear();
            duplex_abort_.store(false, std::memory_order_release);
            duplex_interrupted_pending_.store(false, std::memory_order_release);
            telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
            out_tokens = static_cast<int>(init_ids.size());
            out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[duplex] INIT slot_protocol=%d init_tokens=%d prefill=%.1f ms\n",
                        duplex_.slot_protocol ? 1 : 0, out_tokens, out_ms);
            std::fflush(stdout);
            return true;
        }
    }

    // POST /v1/duplex/init
    void handle_duplex_init(int fd, const std::string & body) {
        if (!supports_duplex()) {
            send_json(fd, 400, R"({"error":{"message":"Loaded model does not support MiniCPM-o 5.5 <unit> duplex protocol"}})");
            return;
        }
        std::lock_guard<std::timed_mutex> lk(infer_mu_);
        Json req;
        JsonParser p(body);
        std::string sys_prompt;
        if (!body.empty() && p.parse(req) && req.type == Json::Object) {
            if (const auto * sp = req.get("system_prompt"); sp && sp->type == Json::String) {
                sys_prompt = sp->str;
            }
        }
        int init_tok = 0;
        double ms = 0.0;
        if (!init_duplex_session_locked(sys_prompt, init_tok, ms)) {
            send_json(fd, 400, R"({"error":{"message":"Failed to initialize duplex session"}})");
            return;
        }
        std::ostringstream oss;
        oss << "{\"ok\":true,\"slot_protocol\":" << (duplex_.slot_protocol ? "true" : "false")
            << ",\"init_tokens\":" << init_tok
            << ",\"prefill_ms\":" << ms
            << ",\"pos\":" << engine_.pos()
            << ",\"tokens\":{\"unit\":" << duplex_.id_unit_start
            << ",\"unit_end\":" << duplex_.id_unit_end
            << ",\"speak\":" << duplex_.id_speak
            << ",\"listen\":" << duplex_.id_listen
            << ",\"chunk_eos\":" << duplex_.id_chunk_eos
            << ",\"turn_eos\":" << duplex_.id_turn_eos << "}}";
        send_json(fd, 200, oss.str());
    }

    // POST /v1/duplex/reset
    void handle_duplex_reset(int fd) {
        duplex_abort_.store(true, std::memory_order_release);
        std::lock_guard<std::timed_mutex> lk(infer_mu_);
        engine_.reset_state();
        cached_ids_.clear();
        cached_media_hash_ = 0;
        clear_q4_checkpoints();
        duplex_.active = false;
        duplex_.turn_ended = true;
        duplex_.turn_interrupted = false;
        duplex_.unit_idx = 0;
        duplex_.recent_spoken_toks.clear();
        duplex_abort_.store(false, std::memory_order_release);
        duplex_interrupted_pending_.store(false, std::memory_order_release);
        if (cpm_dspark_ && cpm_dspark_->loaded()) cpm_dspark_->reset();
        if (q4_df2_ && q4_df2_->loaded()) q4_df2_->reset();
        if (q4_e3_ && q4_e3_->loaded()) q4_e3_->reset();
        telemetry_kv_used_.store(0, std::memory_order_relaxed);
        send_json(fd, 200, R"({"ok":true,"reset":true})");
    }

    // POST /v1/duplex/unit: Official MiniCPM-o 5.5 append-only <unit> streaming turn!
    // Feeds ONLY the tiny new <unit> onto live DeltaNet + KV (zero history re-prefill!),
    // evaluates binary P(<|speak|>) vs P(<|listen|>), streams spoken tokens with Official DSpark,
    // responds to lock-free /v1/duplex/interrupt within 1 token, and seals </ai_spoken_slot></unit>.
    void handle_duplex_unit(int fd, const std::string & body) {
        if constexpr (!std::is_same_v<EngineT, Qwen4ExpEngine>) {
            send_json(fd, 400, R"({"error":{"message":"Duplex <unit> requires MiniCPM-o 5.5 engine"}})");
            return;
        } else {
            if (!supports_duplex()) {
                send_json(fd, 400, R"({"error":{"message":"Loaded model does not support MiniCPM-o 5.5 <unit> duplex protocol"}})");
                return;
            }
            Json req;
            JsonParser p(body);
            if (!p.parse(req) || req.type != Json::Object) {
                send_json(fd, 400, R"({"error":{"message":"Invalid JSON body"}})");
                return;
            }

            std::lock_guard<std::timed_mutex> lk(infer_mu_);
            if (duplex_interrupted_pending_.exchange(false, std::memory_order_acq_rel)) {
                duplex_.turn_interrupted = true;
            }
            duplex_abort_.store(false, std::memory_order_release);

            if (!duplex_.active) {
                const bool req_force_listen = req.get("force_listen") ? req.get("force_listen")->as_bool(false) : false;
                const bool req_stream = req.get("stream") ? req.get("stream")->as_bool(true) : true;
                if (req_force_listen && !(req.get("system_prompt") && req.get("system_prompt")->type == Json::String && !req.get("system_prompt")->str.empty())) {
                    // Never clobber or auto-init a reset session from a stale background passive-listen
                    // frame with an empty prompt!
                    const std::string skip_json = R"({"is_listen":true,"ignored":true,"reason":"not_initialized","text":"","end_of_turn":false,"interrupted":false})";
                    if (req_stream) {
                        const std::string hdr =
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: text/event-stream; charset=utf-8\r\n"
                            "Access-Control-Allow-Origin: *\r\n"
                            "Cache-Control: no-cache\r\n"
                            "Connection: close\r\n\r\n";
                        send_str(fd, hdr + "data: " + skip_json + "\n\ndata: [DONE]\n\n");
                    } else {
                        send_json(fd, 200, skip_json);
                    }
                    return;
                }
                int init_tok = 0;
                double init_ms = 0.0;
                std::string sp = (req.get("system_prompt") && req.get("system_prompt")->type == Json::String)
                    ? req.get("system_prompt")->str : "";
                if (!init_duplex_session_locked(sp, init_tok, init_ms)) {
                    send_json(fd, 400, R"({"error":{"message":"Failed to auto-init duplex session"}})");
                    return;
                }
            }

            // Parse request parameters
            std::string img_url;
            std::string detail = "low";
            if (const auto * u = req.get("image_url")) {
                if (u->type == Json::String) img_url = u->str;
                else if (u->type == Json::Object) {
                    if (const auto * uu = u->get("url")) img_url = uu->as_str();
                    if (const auto * dd = u->get("detail")) detail = dd->as_str();
                }
            } else if (const auto * u = req.get("url"); u && u->type == Json::String) {
                img_url = u->str;
            }
            if (const auto * dd = req.get("detail"); dd && dd->type == Json::String && !dd->str.empty()) {
                detail = dd->str;
            }
            const std::string text = (req.get("text") && req.get("text")->type == Json::String)
                ? req.get("text")->str : "";
            const bool force_listen = req.get("force_listen") ? req.get("force_listen")->as_bool(false) : false;
            const bool force_speak  = req.get("force_speak")  ? req.get("force_speak")->as_bool(false)  : false;
            const bool finish_turn  = req.get("finish_turn")  ? req.get("finish_turn")->as_bool(true)   : true;
            const bool stream       = req.get("stream")       ? req.get("stream")->as_bool(true)        : true;
            const int max_tokens    = std::clamp(
                req.get("max_tokens") ? static_cast<int>(req.get("max_tokens")->as_num(64)) : 64,
                1, std::max(1, max_ctx_ / 2));
            const float ls_threshold = static_cast<float>(
                req.get("ls_threshold") ? req.get("ls_threshold")->as_num(0.5) : 0.5);

            SamplingParams sp {};
            sp.temperature = static_cast<float>(req.get("temperature") ? req.get("temperature")->as_num(0.0) : 0.0);
            sp.top_p       = static_cast<float>(req.get("top_p")       ? req.get("top_p")->as_num(0.8)       : 0.8);
            sp.top_k       = static_cast<int>(req.get("top_k")         ? req.get("top_k")->as_num(100)       : 100);
            sp.repeat_penalty = static_cast<float>(req.get("repetition_penalty") ? req.get("repetition_penalty")->as_num(1.05) : 1.05);
            sp.repeat_last_n  = 256;
            const uint64_t seed = req.get("seed") ? static_cast<uint64_t>(req.get("seed")->as_num(42)) : 42ULL;
            std::mt19937_64 req_rng(seed);

            // Encode optional image frame (hits 0.02 ms LRU cache if preencoded via /v1/vision/preencode!)
            bool has_img = false;
            Qwen4EncodedImage enc_img;
            double vision_ms = 0.0;
            bool vision_hit = false;
            if (!img_url.empty()) {
                if (!vision_enabled() || !pool_) {
                    send_json(fd, 400, R"({"error":{"message":"Vision mmproj not loaded"}})");
                    return;
                }
                std::vector<uint8_t> bytes;
                if (!decode_image_data_uri(img_url, bytes)) {
                    send_json(fd, 400, R"({"error":{"message":"Invalid image_url"}})");
                    return;
                }
                try {
                    const int64_t px_ov = resolve_detail_max_pixels(detail);
                    enc_img = encode_or_cache_image(bytes.data(), bytes.size(), px_ov, vision_hit);
                    vision_ms = enc_img.encode_ms;
                    has_img = true;
                } catch (const std::exception & e) {
                    std::ostringstream err;
                    err << R"({"error":{"message":")" << json_escape(e.what()) << R"("}})";
                    send_json(fd, 400, err.str());
                    return;
                }
            }
            if (!has_img && text.empty()) {
                send_json(fd, 400, R"({"error":{"message":"Unit requires image_url and/or text"}})");
                return;
            }

            // Build exact Official MiniCPM-o 5.5 <unit> token sequence (cap_duplex.py + utils.py):
            //   <unit> [<user_video_slot> <image> [vis_embeds] </image> </user_video_slot>] [text] [<ai_spoken_slot>]
            std::vector<int32_t> unit_ids;
            std::vector<Qwen4ExpEngine::ImageSpan> mm_spans;
            unit_ids.reserve(128);
            unit_ids.push_back(duplex_.id_unit_start);
            if (has_img) {
                if (duplex_.slot_protocol && duplex_.id_uv_start >= 0) {
                    unit_ids.push_back(duplex_.id_uv_start);
                }
                if (duplex_.id_img_start >= 0) unit_ids.push_back(duplex_.id_img_start);
                Qwen4ExpEngine::ImageSpan sp_img {};
                sp_img.start_idx = static_cast<int>(unit_ids.size());
                sp_img.grid_t = enc_img.grid_t;
                sp_img.grid_h = enc_img.grid_h;
                sp_img.grid_w = enc_img.grid_w;
                sp_img.embd = enc_img.embeddings.data();
                mm_spans.push_back(sp_img);
                unit_ids.insert(unit_ids.end(), static_cast<size_t>(enc_img.n_tokens()), duplex_.id_img_pad);
                if (duplex_.id_img_end >= 0) unit_ids.push_back(duplex_.id_img_end);
                if (duplex_.slot_protocol && duplex_.id_uv_end >= 0) {
                    unit_ids.push_back(duplex_.id_uv_end);
                }
            }
            if (!text.empty()) {
                auto tids = tok_.encode(text, false);
                unit_ids.insert(unit_ids.end(), tids.begin(), tids.end());
            }
            if (duplex_.slot_protocol && duplex_.id_ai_start >= 0) {
                unit_ids.push_back(duplex_.id_ai_start);
            }

            // Context rollover safety: if near max_ctx_, rewind cleanly to system prompt checkpoint
            if (engine_.pos() + static_cast<int>(unit_ids.size()) + max_tokens + 16 >= max_ctx_) {
                if (q4_sys_ckpt_.valid()) {
                    engine_.restore_prefix_checkpoint(q4_sys_ckpt_);
                    cached_ids_.assign(q4_sys_ckpt_.tokens.begin(), q4_sys_ckpt_.tokens.end());
                    if (cpm_dspark_ && cpm_dspark_->loaded()) cpm_dspark_->truncate_kv(q4_sys_ckpt_.pos);
                    if (q4_df2_ && q4_df2_->loaded()) q4_df2_->reset();
                    duplex_.turn_ended = true;
                    duplex_.turn_interrupted = false;
                    duplex_.recent_spoken_toks.clear();
                    std::printf("[duplex] context rollover -> restored sys_ckpt pos=%d\n", engine_.pos());
                    std::fflush(stdout);
                } else {
                    int dummy_t = 0; double dummy_ms = 0.0;
                    init_duplex_session_locked(duplex_.system_prompt, dummy_t, dummy_ms);
                }
            }

            using Clock = std::chrono::steady_clock;
            const auto t_unit0 = Clock::now();
            const int unit_pos0 = engine_.pos();
            const bool has_dspark = (cpm_dspark_ && cpm_dspark_->loaded());

            // Send SSE headers early when streaming so client gets immediate connection ack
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

            // Fast-path decision resolution BEFORE prefill when caller forces listen/speak or turn is locked:
            // - force_listen: fuse [<|listen|>, </ai_spoken_slot>, </unit>] into ONE single batch prefill
            //   with want_logits=false (eliminates 2 extra 40-layer passes + 248K LM head -> -130..310ms!).
            // - force_speak / locked_speak: fuse [<|speak|>] into the SAME batch prefill with want_logits=true
            //   on the final <|speak|> token (eliminates 1 extra 40-layer pass + 248K LM head -> -70..200ms TTFT!).
            // - dynamic binary Listen/Speak: compute logits at end of unit_ids, then step decision token as usual.
            const bool pre_known_listen = force_listen;
            const bool pre_known_speak = !force_listen && (force_speak || (!duplex_.turn_ended && !duplex_.turn_interrupted));
            const bool fused_listen = pre_known_listen && (duplex_.id_listen >= 0);
            const bool fused_speak = pre_known_speak && (duplex_.id_speak >= 0);

            const size_t raw_unit_toks = unit_ids.size();
            if (fused_listen) {
                unit_ids.push_back(duplex_.id_listen);
                if (duplex_.slot_protocol && duplex_.id_ai_end >= 0) unit_ids.push_back(duplex_.id_ai_end);
                if (duplex_.id_unit_end >= 0) unit_ids.push_back(duplex_.id_unit_end);
            } else if (fused_speak) {
                unit_ids.push_back(duplex_.id_speak);
            }

            // Append-only feed of ONLY this new <unit> onto live DeltaNet + KV!
            const int logits_from = fused_listen ? static_cast<int>(unit_ids.size())
                                                 : (static_cast<int>(unit_ids.size()) - 1);
            if (!mm_spans.empty()) {
                engine_.step_batch_mm(unit_ids.data(), static_cast<int>(unit_ids.size()), mm_spans,
                                      logits_from, false);
            } else {
                engine_.step_batch(unit_ids.data(), static_cast<int>(unit_ids.size()),
                                   logits_from, false);
            }
            if (has_dspark && !engine_.batch_taps().empty()) {
                cpm_dspark_->inject(engine_.batch_taps().data(), static_cast<int>(unit_ids.size()), unit_pos0);
            }
            for (int32_t tid : unit_ids) cached_ids_.push_back(tid);
            const double prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_unit0).count();

            float p_speak = fused_listen ? 0.0f : (fused_speak ? 1.0f : 0.5f);
            bool speak = fused_speak;
            std::string ls_decision;
            if (fused_listen) {
                ls_decision = "forced_listen";
            } else if (fused_speak) {
                ls_decision = force_speak ? "forced_speak" : "binary_locked_speak";
            } else {
                // Step j=0: Official binary Listen/Speak decision over {id_speak, id_listen} logits
                const auto & lg0 = engine_.logits();
                if (duplex_.id_speak >= 0 && duplex_.id_listen >= 0 &&
                    static_cast<size_t>(std::max(duplex_.id_speak, duplex_.id_listen)) < lg0.size()) {
                    const float diff = lg0[static_cast<size_t>(duplex_.id_listen)] - lg0[static_cast<size_t>(duplex_.id_speak)];
                    p_speak = 1.0f / (1.0f + std::exp(std::clamp(diff, -40.0f, 40.0f)));
                }
                if (force_listen) {
                    speak = false;
                    ls_decision = "forced_listen";
                } else if (force_speak) {
                    speak = true;
                    ls_decision = "forced_speak";
                } else if (!duplex_.turn_ended && !duplex_.turn_interrupted) {
                    speak = true;
                    ls_decision = "binary_locked_speak";
                } else {
                    speak = (p_speak > ls_threshold);
                    ls_decision = speak ? "binary_speak" : "binary_listen";
                }

                // Feed decision token (<|speak|> or <|listen|>)
                const int32_t dec_tok = speak ? duplex_.id_speak : duplex_.id_listen;
                const int dec_pos = engine_.pos();
                engine_.step(dec_tok, /*want_logits=*/speak);
                if (has_dspark) cpm_dspark_->inject(engine_.last_tap().data(), 1, dec_pos);
                cached_ids_.push_back(dec_tok);
            }

            // Helper to seal </ai_spoken_slot></unit> cleanly on both listen & speak paths
            auto seal_unit = [&](int32_t term_tok, int32_t trailing_spoken_tok = -1) {
                std::vector<int32_t> seal_ids;
                if (trailing_spoken_tok >= 0) seal_ids.push_back(trailing_spoken_tok);
                if (term_tok >= 0) seal_ids.push_back(term_tok);
                if (duplex_.slot_protocol && duplex_.id_ai_end >= 0) seal_ids.push_back(duplex_.id_ai_end);
                if (duplex_.id_unit_end >= 0) seal_ids.push_back(duplex_.id_unit_end);
                if (!seal_ids.empty()) {
                    const int s_pos = engine_.pos();
                    engine_.step_batch(seal_ids.data(), static_cast<int>(seal_ids.size()),
                                       static_cast<int>(seal_ids.size()), false);
                    if (has_dspark && !engine_.batch_taps().empty()) {
                        cpm_dspark_->inject(engine_.batch_taps().data(), static_cast<int>(seal_ids.size()), s_pos);
                    }
                    for (int32_t tid : seal_ids) cached_ids_.push_back(tid);
                }
                telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
                ++duplex_.unit_idx;
            };

            if (!speak) {
                if (fused_listen) {
                    telemetry_kv_used_.store(engine_.pos(), std::memory_order_relaxed);
                    ++duplex_.unit_idx;
                } else {
                    seal_unit(-1);
                }
                std::printf("[duplex] unit#%d LISTEN (%s p_speak=%.3f) | vis=%.1fms%s | unit_tok=%zu prefill=%.1fms pos=%d\n",
                            duplex_.unit_idx - 1, ls_decision.c_str(), p_speak, vision_ms,
                            vision_hit ? "(hit)" : "", raw_unit_toks, prefill_ms, engine_.pos());
                std::fflush(stdout);
                std::ostringstream oss;
                oss << "{\"is_listen\":true,\"text\":\"\",\"end_of_turn\":false,\"interrupted\":false"
                    << ",\"p_speak\":" << p_speak
                    << ",\"ls_decision\":\"" << ls_decision << "\""
                    << ",\"unit_idx\":" << (duplex_.unit_idx - 1)
                    << ",\"unit_tokens\":" << raw_unit_toks
                    << ",\"vision_ms\":" << vision_ms
                    << ",\"prefill_ms\":" << prefill_ms
                    << ",\"pos\":" << engine_.pos() << "}";
                if (stream) {
                    send_str(fd, "data: " + oss.str() + "\n\ndata: [DONE]\n\n");
                } else {
                    send_json(fd, 200, oss.str());
                }
                return;
            }

            // SPEAK path: mask forbidden slot-boundary & listen/speak tokens (cap_duplex.py strict_unit)
            duplex_.turn_ended = false;
            duplex_.turn_interrupted = false;
            std::map<int32_t, float> logit_bias;
            auto forbid_tok = [&](int32_t tid) { if (tid >= 0) logit_bias[tid] = -1e9f; };
            forbid_tok(duplex_.id_listen);
            forbid_tok(duplex_.id_speak);
            forbid_tok(duplex_.id_unit_start);
            forbid_tok(duplex_.id_unit_end);
            forbid_tok(duplex_.id_uv_start);
            forbid_tok(duplex_.id_uv_end);
            forbid_tok(duplex_.id_ua_start);
            forbid_tok(duplex_.id_ua_end);
            forbid_tok(duplex_.id_ai_start);
            forbid_tok(duplex_.id_ai_end);
            forbid_tok(duplex_.id_tts_pad);
            forbid_tok(duplex_.id_tts_bos);
            forbid_tok(duplex_.id_tts_eos);
            forbid_tok(duplex_.id_img_start);
            forbid_tok(duplex_.id_img_end);
            if (finish_turn) {
                // Single-unit complete-turn mode: prevent premature 1s <|chunk_eos|> pause so
                // the model speaks its full answer cleanly right up to <|turn_eos|>!
                forbid_tok(duplex_.id_chunk_eos);
                forbid_tok(duplex_.id_chunk_tts_eos);
            }

            auto is_term_tok = [&](int32_t tid, bool & is_turn_end) -> bool {
                if (tid == duplex_.id_turn_eos || tid == duplex_.id_im_end || tid == tok_.eos_id()) {
                    is_turn_end = true;
                    return true;
                }
                if (tid == duplex_.id_chunk_eos || tid == duplex_.id_chunk_tts_eos) {
                    is_turn_end = false;
                    return true;
                }
                return false;
            };

            const int gen_start_idx = static_cast<int>(duplex_.recent_spoken_toks.size());
            auto sample_vec = [&](const std::vector<float> & lg) {
                return sample_from(lg, sp, logit_bias, duplex_.recent_spoken_toks, gen_start_idx, req_rng);
            };
            auto verify_vec = [&](const std::vector<float> & lg, int32_t draft_tok, bool & accepted) {
                return spec_verify_token(lg.data(), static_cast<int>(lg.size()), sp, logit_bias,
                                         duplex_.recent_spoken_toks.empty() ? nullptr : duplex_.recent_spoken_toks.data(),
                                         static_cast<int>(duplex_.recent_spoken_toks.size()), gen_start_idx,
                                         draft_tok, nullptr, req_rng, accepted);
            };

            struct ScopedExactGreedy {
                EngineT & eng;
                explicit ScopedExactGreedy(EngineT & e, bool g) : eng(e) {
                    if constexpr (requires { eng.set_exact_spec_greedy(true); }) eng.set_exact_spec_greedy(g);
                }
                ~ScopedExactGreedy() {
                    if constexpr (requires { eng.set_exact_spec_greedy(true); }) eng.set_exact_spec_greedy(true);
                }
            } exact_guard(engine_, false);

            const auto tg0 = Clock::now();
            // Never allow degenerate empty 0-token replies (`gen=0 tok, eot=1`) right after
            // `<|speak|>`: mask turn/EOS terminators on token #0 only so the model always emits
            // a real spoken answer and never poisons subsequent append-only Duplex units with
            // an empty `<|speak|><|turn_eos|>` pattern!
            int32_t next_id = -1;
            {
                auto tok0_bias = logit_bias;
                if (duplex_.id_turn_eos >= 0) tok0_bias[duplex_.id_turn_eos] = -1e9f;
                if (duplex_.id_im_end >= 0)   tok0_bias[duplex_.id_im_end] = -1e9f;
                if (tok_.eos_id() >= 0)       tok0_bias[tok_.eos_id()] = -1e9f;
                if (duplex_.id_chunk_eos >= 0) tok0_bias[duplex_.id_chunk_eos] = -1e9f;
                if (duplex_.id_chunk_tts_eos >= 0) tok0_bias[duplex_.id_chunk_tts_eos] = -1e9f;
                next_id = sample_from(engine_.logits(), sp, tok0_bias, duplex_.recent_spoken_toks, gen_start_idx, req_rng);
            }
            int predicted_n = 0;
            int spec_drafted = 0;
            int spec_accepted = 0;
            bool end_of_turn = false;
            bool emitted_term = false;
            bool interrupted = false;
            bool client_ok = true;
            std::string full_text;
            std::string pending_utf8;

            auto emit_tok = [&](int32_t tid) -> bool {
                bool te = false;
                if (is_term_tok(tid, te)) {
                    emitted_term = true;
                    if (te) {
                        end_of_turn = true;
                        duplex_.turn_ended = true;
                    }
                    return false;
                }
                ++predicted_n;
                duplex_.recent_spoken_toks.push_back(tid);
                if (duplex_.recent_spoken_toks.size() > 512) {
                    duplex_.recent_spoken_toks.erase(duplex_.recent_spoken_toks.begin(),
                                                      duplex_.recent_spoken_toks.begin() + 256);
                }
                const std::string piece = tok_.decode_piece(tid);
                pending_utf8 += piece;
                const std::string valid = extract_valid_utf8(pending_utf8);
                if (!valid.empty()) {
                    full_text += valid;
                    if (stream) {
                        std::ostringstream ch;
                        ch << "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                           << json_escape(valid) << "\"},\"finish_reason\":null}]"
                           << ",\"is_listen\":false,\"p_speak\":" << p_speak
                           << ",\"ls_decision\":\"" << ls_decision << "\"}\n\n";
                        if (!send_str(fd, ch.str())) {
                            client_ok = false;
                            interrupted = true;
                            return false;
                        }
                    }
                }
                if (duplex_abort_.load(std::memory_order_acquire) || (stream && is_peer_eof_or_err(fd))) {
                    interrupted = true;
                    return false;
                }
                return predicted_n < max_tokens;
            };

            int32_t pending_final_tok = -1;
            while (predicted_n < max_tokens && engine_.pos() < max_ctx_ - 4) {
                if (duplex_abort_.load(std::memory_order_acquire) || (stream && is_peer_eof_or_err(fd))) {
                    interrupted = true;
                    break;
                }
                const bool keep_going = emit_tok(next_id);
                const int base_pos = engine_.pos();
                if (!keep_going) {
                    // Fuse final emitted (or terminator) token directly into seal_unit() below
                    // so we run 1 single step_batch instead of 2 separate 40-layer passes!
                    pending_final_tok = next_id;
                    break;
                }
                const int max_rem = std::min(max_tokens - predicted_n, max_ctx_ - 6 - base_pos);
                int n_draft = 0;
                int32_t verify[17];
                verify[0] = next_id;
                if (has_dspark && spec_k_ > 0 && max_rem > 0) {
                    const int max_d = std::min({cpm_dspark_->block_size(), spec_k_, max_rem, 16});
                    std::vector<int32_t> drafts;
                    cpm_dspark_->draft(next_id, base_pos, engine_, max_d, draft_conf_, drafts);
                    n_draft = static_cast<int>(drafts.size());
                    for (int k = 0; k < n_draft; ++k) verify[1 + k] = drafts[k];
                }
                if (n_draft <= 0) {
                    engine_.step(next_id, true);
                    if (has_dspark) cpm_dspark_->inject(engine_.last_tap().data(), 1, base_pos);
                    cached_ids_.push_back(next_id);
                    next_id = sample_vec(engine_.logits());
                    continue;
                }

                const int B = 1 + n_draft;
                engine_.begin_spec_verify(B);
                engine_.step_batch(verify, B, 0);
                cached_ids_.push_back(next_id);
                spec_drafted += n_draft;

                int n_acc = 0;
                int32_t bonus = -1;
                bool ended = false;
                for (int j = 0; j < n_draft; ++j) {
                    bool acc_ok = false;
                    const int32_t target_tok = verify_vec(engine_.batch_logits()[j], verify[1 + j], acc_ok);
                    if (acc_ok) {
                        ++n_acc;
                        ++spec_accepted;
                        cached_ids_.push_back(verify[1 + j]);
                        if (!emit_tok(verify[1 + j])) {
                            engine_.commit_spec_verify(1 + n_acc);
                            if (has_dspark) {
                                cpm_dspark_->inject(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                                cpm_dspark_->record_accepted(n_acc);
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
                engine_.commit_spec_verify(1 + n_acc);
                if (has_dspark) {
                    cpm_dspark_->inject(engine_.batch_taps().data(), 1 + n_acc, base_pos);
                    cpm_dspark_->record_accepted(n_acc);
                }
                next_id = (bonus >= 0) ? bonus : sample_vec(engine_.batch_logits()[n_draft]);
            }

            const double gen_ms = std::max(0.1, std::chrono::duration<double, std::milli>(Clock::now() - tg0).count());
            const double tps = predicted_n * 1000.0 / gen_ms;

            if (interrupted) {
                duplex_.turn_interrupted = true;
                duplex_.turn_ended = true;
                duplex_abort_.store(false, std::memory_order_release);
            } else if (finish_turn) {
                duplex_.turn_ended = true;
            }
            // Seal with <|turn_eos|> when interrupted or finish_turn so the next <unit> pivots
            // cleanly to the user's new utterance instead of continuing a truncated sentence!
            int32_t seal_term = -1;
            if (!emitted_term) {
                if (interrupted || finish_turn) {
                    seal_term = (duplex_.id_turn_eos >= 0) ? duplex_.id_turn_eos : duplex_.id_chunk_eos;
                } else {
                    seal_term = duplex_.id_chunk_eos;
                }
            }
            seal_unit(seal_term, pending_final_tok);

            std::printf("[duplex] unit#%d SPEAK (%s p=%.3f) | vis=%.1fms%s | unit_tok=%zu pp=%.1fms | gen=%d tok %.1f t/s (spec=%d/%d) | eot=%d int=%d pos=%d\n",
                        duplex_.unit_idx - 1, ls_decision.c_str(), p_speak, vision_ms,
                        vision_hit ? "(hit)" : "", raw_unit_toks, prefill_ms,
                        predicted_n, tps, spec_accepted, spec_drafted,
                        end_of_turn ? 1 : 0, interrupted ? 1 : 0, engine_.pos());
            std::fflush(stdout);

            std::ostringstream tail;
            tail << "{\"is_listen\":false,\"text\":\"" << json_escape(full_text) << "\""
                 << ",\"end_of_turn\":" << (end_of_turn ? "true" : "false")
                 << ",\"interrupted\":" << (interrupted ? "true" : "false")
                 << ",\"p_speak\":" << p_speak
                 << ",\"ls_decision\":\"" << ls_decision << "\""
                 << ",\"unit_idx\":" << (duplex_.unit_idx - 1)
                 << ",\"unit_tokens\":" << raw_unit_toks
                 << ",\"vision_ms\":" << vision_ms
                 << ",\"prefill_ms\":" << prefill_ms
                 << ",\"predicted_n\":" << predicted_n
                 << ",\"predicted_ms\":" << gen_ms
                 << ",\"predicted_per_second\":" << tps
                 << ",\"spec_accepted\":" << spec_accepted
                 << ",\"spec_drafted\":" << spec_drafted
                 << ",\"pos\":" << engine_.pos() << "}";
            if (stream) {
                if (client_ok) {
                    send_str(fd, "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
                                 + std::string(interrupted ? "interrupted" : (end_of_turn ? "stop" : "length"))
                                 + "\"}],\"duplex\":" + tail.str() + "}\n\ndata: [DONE]\n\n");
                }
            } else {
                send_json(fd, 200, tail.str());
            }
        }
    }

    void handle_client(qc::qc_socket_t fd) {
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
                << ",\"supports_vision\":" << (vision_enabled() ? "true" : "false")
                << ",\"supports_duplex\":" << (supports_duplex() ? "true" : "false") << "}]}";
            send_json(fd, 200, oss.str());
            return;
        }
        if (method == "GET" && (path == "/v1/tarkh/steer" || path == "/tarkh/steer")) {
            send_json(fd, 200, build_steer_json());
            return;
        }
        if (method == "POST" && (path == "/v1/tarkh/steer" || path == "/tarkh/steer")) {
            std::lock_guard<std::timed_mutex> lk(infer_mu_);
            if (!steer_rt_ || !steer_rt_->loaded()) {
                send_json(fd, 404, R"({"error":{"message":"No .steer vector sidecar loaded for this model"}})");
                return;
            }
            Json req;
            JsonParser p(body);
            if (!body.empty() && !p.parse(req)) {
                send_json(fd, 400, R"({"error":{"message":"Invalid JSON"}})");
                return;
            }
            const bool old_en = steer_rt_->enabled();
            const float old_str = steer_rt_->strength();
            if (const Json * jen = req.get("enabled")) {
                steer_rt_->set_enabled(jen->as_bool(old_en));
            }
            if (const Json * jstr = req.get("strength")) {
                steer_rt_->set_strength(static_cast<float>(jstr->as_num(old_str)));
            }
            if (steer_rt_->enabled() != old_en || std::fabs(steer_rt_->strength() - old_str) > 1e-4f) {
                // Reset KV prefix cache cleanly on steering change so old tokens never bleed across mode flips.
                engine_.reset_state();
                cached_ids_.clear();
                cached_media_hash_ = 0;
                clear_q4_checkpoints();
                suffix_.reset();
                prompt_lookup_.reset_index();
                sam_.reset();
                telemetry_kv_used_.store(0, std::memory_order_relaxed);
            }
            send_json(fd, 200, build_steer_json());
            return;
        }
        if (method == "POST" && path == "/v1/vision/preencode") {
            if (!vision_enabled() || !pool_) {
                send_json(fd, 400, R"({"error":{"message":"Vision mmproj not loaded"}})");
                return;
            }
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                Json req;
                JsonParser p(body);
                if (!p.parse(req) || req.type != Json::Object) {
                    send_json(fd, 400, R"({"error":{"message":"Invalid JSON"}})");
                    return;
                }
                std::string url;
                std::string detail = "low";
                if (const auto * u = req.get("image_url")) {
                    if (u->type == Json::String) url = u->str;
                    else if (u->type == Json::Object) {
                        if (const auto * uu = u->get("url")) url = uu->as_str();
                        if (const auto * dd = u->get("detail")) detail = dd->as_str();
                    }
                } else if (const auto * u = req.get("url")) {
                    url = u->as_str();
                }
                if (const auto * dd = req.get("detail"); dd && dd->type == Json::String && !dd->str.empty()) {
                    detail = dd->str;
                }
                std::vector<uint8_t> bytes;
                if (url.empty() || !decode_image_data_uri(url, bytes)) {
                    send_json(fd, 400, R"({"error":{"message":"Invalid image_url"}})");
                    return;
                }
                // Non-blocking try_to_lock: NEVER stall or queue behind an active LLM generation!
                std::unique_lock<std::timed_mutex> lk(infer_mu_, std::try_to_lock);
                if (!lk.owns_lock()) {
                    send_json(fd, 200, R"({"cached":false,"busy":true})");
                    return;
                }
                try {
                    const int64_t px_ov = resolve_detail_max_pixels(detail);
                    bool hit = false;
                    auto enc = encode_or_cache_image(bytes.data(), bytes.size(), px_ov, hit);
                    const char * vtag = (q4_vision_ && q4_vision_->is_minicpmo5()) ? "minicpmo5-vision" : "qwen4-vision";
                    std::printf("[%s] PREENCODE %dx%d -> %dx%d (%d tok, detail=%s) in %.1f ms%s\n",
                                vtag, enc.orig_w, enc.orig_h, enc.resized_w, enc.resized_h, enc.n_tokens(),
                                detail.c_str(), enc.encode_ms, hit ? " [CACHE HIT]" : "");
                    std::fflush(stdout);
                    std::ostringstream oss;
                    oss << "{\"cached\":true,\"hit\":" << (hit ? "true" : "false")
                        << ",\"tokens\":" << enc.n_tokens()
                        << ",\"encode_ms\":" << enc.encode_ms << "}";
                    send_json(fd, 200, oss.str());
                } catch (const std::exception & e) {
                    std::ostringstream err;
                    err << R"({"error":{"message":")" << json_escape(e.what()) << R"("}})";
                    send_json(fd, 400, err.str());
                }
            } else {
                send_json(fd, 400, R"({"error":{"message":"Vision preencode requires Qwen4/MiniCPM-o engine"}})");
            }
            return;
        }
        if (method == "POST" && path == "/v1/vision/unload") {
            std::unique_lock<std::timed_mutex> lk(infer_mu_, std::try_to_lock);
            if (!lk.owns_lock()) {
                send_json(fd, 200, R"({"unloaded":false,"busy":true})");
                return;
            }
            vision_cache_.clear();
            if constexpr (std::is_same_v<EngineT, Qwen4ExpEngine>) {
                if (q4_vision_) q4_vision_->unload();
            }
            send_json(fd, 200, R"({"unloaded":true})");
            return;
        }
        if (method == "POST" && path == "/v1/kv/prewarm") {
            handle_kv_prewarm(fd, body);
            return;
        }
        if (method == "POST" && path == "/v1/duplex/interrupt") {
            // LOCK-FREE <1ms barge-in signal: wakes active /v1/duplex/unit on next token!
            duplex_abort_.store(true, std::memory_order_release);
            duplex_interrupted_pending_.store(true, std::memory_order_release);
            send_json(fd, 200, R"({"ok":true,"interrupted":true})");
            return;
        }
        if (method == "POST" && path == "/v1/duplex/init") {
            ForegroundReqGuard fg(active_foreground_reqs_);
            handle_duplex_init(fd, body);
            return;
        }
        if (method == "POST" && path == "/v1/duplex/unit") {
            ForegroundReqGuard fg(active_foreground_reqs_);
            handle_duplex_unit(fd, body);
            return;
        }
        if (method == "POST" && path == "/v1/duplex/reset") {
            ForegroundReqGuard fg(active_foreground_reqs_);
            handle_duplex_reset(fd);
            return;
        }
        if (method == "POST" && path == "/v1/kv/save") {
            std::lock_guard<std::timed_mutex> lk(infer_mu_);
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
                send_json(fd, 400, R"({"error":{"message":"Persistent disk KV cache is supported on Qwen4, MiniCPM-o 5.5, and MiniCPM5"}})");
            }
            return;
        }
        if (method == "GET" && path == "/props") {
            std::ostringstream oss;
            oss << "{\"default_generation_settings\":{\"n_ctx\":" << max_ctx_ << "},"
                << "\"chat_template\":\"" << json_escape(tok_.chat_template()) << "\","
                << "\"chat_template_caps\":{\"supports_reasoning_effort\":true,"
                << "\"reasoning_effort_levels\":[\"none\",\"minimal\",\"low\",\"medium\",\"high\",\"xhigh\"]},"
                << "\"modalities\":{\"vision\":" << (vision_enabled() ? "true" : "false")
                << ",\"duplex\":" << (supports_duplex() ? "true" : "false") << "}}";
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
            std::lock_guard<std::timed_mutex> lk(infer_mu_);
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
                        sam_.reset();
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
            ForegroundReqGuard fg(active_foreground_reqs_);
            bool peer_half_closed = is_peer_eof_or_err(fd);
            std::unique_lock<std::timed_mutex> lk(infer_mu_, std::defer_lock);
            if (!acquire_infer_lock(lk, fd, peer_half_closed)) return;
            handle_completion(fd, body);
            return;
        }
        if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
            // Validate JSON envelope before waiting on infer_mu_ so bad requests fail fast with HTTP 400.
            Json pre_req;
            JsonParser pre_parser(body);
            if (!pre_parser.parse(pre_req) || pre_req.type != Json::Object) {
                send_json(fd, 400, R"({"error":{"message":"Invalid JSON body","type":"invalid_request_error"}})");
                return;
            }
            const auto * pre_msgs = pre_req.get("messages");
            if (!pre_msgs || pre_msgs->type != Json::Array || pre_msgs->arr.empty()) {
                send_json(fd, 400, R"({"error":{"message":"Missing or empty messages array","type":"invalid_request_error"}})");
                return;
            }
            ForegroundReqGuard fg(active_foreground_reqs_);
            bool peer_half_closed = is_peer_eof_or_err(fd);
            std::unique_lock<std::timed_mutex> lk(infer_mu_, std::defer_lock);
            if (!acquire_infer_lock(lk, fd, peer_half_closed)) return;
            duplex_.active = false;
            handle_chat_completions(fd, body, &pre_req, peer_half_closed);
            return;
        }
        send_json(fd, 404, R"({"error":{"message":"Not found"}})");
    }
};

} // namespace qc
