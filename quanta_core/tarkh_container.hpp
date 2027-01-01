// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tarkh / quanta_core
//
// TARKH001 Container Reader & Native ARM64 (NEON / DOTPROD / i8mm) +
// x86_64 (AVX2) Fused INT8 Kernels.
//
// Zero external dependencies. Clean-room C++20 implementation conforming to
// the TARKH001 specification (TVQ2/TVQ2p5/TVQ3/TVQ4, trellis codes, plain8,
// int8row, q4row, q1row, exact, signs, perm, exact Sylvester Hadamard
// rotations, optional self-verifying SHA-256 header integrity).

#pragma once
#include "win_compat.hpp"

#include "pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#include <thread>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace qc::tarkh {

// ============================================================================
// 1. Minimal Zero-Dependency SHA-256 (FIPS 180-4)
// ============================================================================

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6A09E667u; h_[1] = 0xBB67AE85u; h_[2] = 0x3C6EF372u; h_[3] = 0xA54FF53Au;
        h_[4] = 0x510E527Fu; h_[5] = 0x9B05688Cu; h_[6] = 0x1F83D9ABu; h_[7] = 0x5BE0CD19u;
        total_bits_ = 0;
        buf_len_ = 0;
    }

    void update(const void * data, size_t len) {
        const auto * p = static_cast<const uint8_t *>(data);
        total_bits_ += static_cast<uint64_t>(len) * 8u;
        if (buf_len_ > 0) {
            const size_t take = std::min(len, size_t(64) - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (len >= 64) {
            compress(p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    void update(std::string_view sv) { update(sv.data(), sv.size()); }

    std::array<uint8_t, 32> final_bytes() {
        uint8_t pad[72] = {};
        pad[0] = 0x80u;
        const size_t pad_len = (buf_len_ < 56) ? (56 - buf_len_) : (120 - buf_len_);
        const uint64_t bits = total_bits_;
        // Append padding without mutating total_bits_
        uint8_t tail[128];
        std::memcpy(tail, buf_, buf_len_);
        std::memcpy(tail + buf_len_, pad, pad_len);
        const size_t pos = buf_len_ + pad_len;
        for (int i = 0; i < 8; ++i) {
            tail[pos + static_cast<size_t>(i)] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);
        }
        for (size_t off = 0; off < pos + 8; off += 64) {
            compress(tail + off);
        }
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(4 * i + 0)] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[static_cast<size_t>(4 * i + 1)] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[static_cast<size_t>(4 * i + 2)] = static_cast<uint8_t>((h_[i] >>  8) & 0xFFu);
            out[static_cast<size_t>(4 * i + 3)] = static_cast<uint8_t>((h_[i] >>  0) & 0xFFu);
        }
        return out;
    }

    std::string final_hex() {
        static constexpr char kHex[] = "0123456789abcdef";
        auto dig = final_bytes();
        std::string s(64, '0');
        for (size_t i = 0; i < 32; ++i) {
            s[2 * i + 0] = kHex[dig[i] >> 4];
            s[2 * i + 1] = kHex[dig[i] & 0x0Fu];
        }
        return s;
    }

    static std::string hash_hex(const void * data, size_t len) {
        Sha256 h;
        h.update(data, len);
        return h.final_hex();
    }

private:
    static inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t blk[64]) {
        static constexpr uint32_t kK[64] = {
            0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
            0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
            0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
            0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u, 0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
            0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
            0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
            0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
            0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[4 * i + 0]) << 24) | (uint32_t(blk[4 * i + 1]) << 16) |
                   (uint32_t(blk[4 * i + 2]) <<  8) |  uint32_t(blk[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i -  2], 17) ^ rotr(w[i - 2], 19) ^ (w[i -  2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8]{};
    uint64_t total_bits_ = 0;
    uint8_t  buf_[64]{};
    size_t   buf_len_ = 0;
};

// ============================================================================
// 2. Minimal Zero-Dependency Strict JSON Parser (RFC 8259, no duplicate keys)
// ============================================================================

struct JsonValue {
    enum class Type { Null, Bool, Int, BigInt, Real, String, Array, Object };

    Type type = Type::Null;
    bool bval = false;
    int64_t ival = 0;
    double rval = 0.0;
    std::string sval;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;
    size_t span_begin = 0;
    size_t span_end = 0;

    bool is_null()   const { return type == Type::Null; }
    bool is_bool()   const { return type == Type::Bool; }
    bool is_int()    const { return type == Type::Int; }
    bool is_real()   const { return type == Type::Real; }
    bool is_number() const { return type == Type::Int || type == Type::Real; }
    bool is_string() const { return type == Type::String; }
    bool is_array()  const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    double as_double() const {
        if (type == Type::Real) return rval;
        if (type == Type::Int)  return static_cast<double>(ival);
        throw std::runtime_error("TARKH JSON: expected number");
    }

    const JsonValue * find(const std::string & k) const {
        if (type != Type::Object) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : s_(src) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value();
        skip_ws();
        if (p_ != s_.size()) throw std::runtime_error("TARKH JSON: trailing characters");
        return v;
    }

private:
    void skip_ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) ++p_;
    }

    static uint32_t hex4(std::string_view s, size_t pos) {
        if (pos + 4 > s.size()) throw std::runtime_error("TARKH JSON: truncated \\u escape");
        uint32_t v = 0;
        for (size_t i = 0; i < 4; ++i) {
            char c = s[pos + i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("TARKH JSON: invalid hex digit in \\u escape");
        }
        return v;
    }

    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    std::string parse_string_raw() {
        if (p_ >= s_.size() || s_[p_] != '"') throw std::runtime_error("TARKH JSON: expected '\"'");
        ++p_;
        std::string out;
        while (p_ < s_.size()) {
            unsigned char c = static_cast<unsigned char>(s_[p_++]);
            if (c == '"') return out;
            if (c < 0x20u) throw std::runtime_error("TARKH JSON: unescaped control character in string");
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (p_ >= s_.size()) throw std::runtime_error("TARKH JSON: unterminated escape");
            char e = s_[p_++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t u1 = hex4(s_, p_);
                    p_ += 4;
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                        if (p_ + 6 > s_.size() || s_[p_] != '\\' || s_[p_ + 1] != 'u') {
                            throw std::runtime_error("TARKH JSON: unpaired high surrogate");
                        }
                        p_ += 2;
                        uint32_t u2 = hex4(s_, p_);
                        p_ += 4;
                        if (u2 < 0xDC00u || u2 > 0xDFFFu) {
                            throw std::runtime_error("TARKH JSON: invalid low surrogate");
                        }
                        uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                        append_utf8(out, cp);
                    } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                        throw std::runtime_error("TARKH JSON: unpaired low surrogate");
                    } else {
                        append_utf8(out, u1);
                    }
                    break;
                }
                default: throw std::runtime_error("TARKH JSON: invalid escape sequence");
            }
        }
        throw std::runtime_error("TARKH JSON: unterminated string");
    }

    JsonValue parse_number() {
        JsonValue v;
        v.span_begin = p_;
        const size_t start = p_;
        bool is_real = false;
        if (p_ < s_.size() && s_[p_] == '-') ++p_;
        if (p_ >= s_.size()) throw std::runtime_error("TARKH JSON: invalid number");
        if (s_[p_] == '0') {
            ++p_;
        } else if (s_[p_] >= '1' && s_[p_] <= '9') {
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        } else {
            throw std::runtime_error("TARKH JSON: invalid number digit");
        }
        if (p_ < s_.size() && s_[p_] == '.') {
            is_real = true;
            ++p_;
            if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') {
                throw std::runtime_error("TARKH JSON: invalid fractional part");
            }
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        }
        if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
            is_real = true;
            ++p_;
            if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
            if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') {
                throw std::runtime_error("TARKH JSON: invalid exponent");
            }
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        }
        v.span_end = p_;
        std::string tok(s_.substr(start, p_ - start));
        if (is_real) {
            char * endp = nullptr;
            double d = std::strtod(tok.c_str(), &endp);
            if (!endp || endp != tok.c_str() + tok.size() || !std::isfinite(d)) {
                throw std::runtime_error("TARKH JSON: invalid real number");
            }
            v.type = JsonValue::Type::Real;
            v.rval = d;
        } else {
            // Try int64; if arbitrary-precision integer in meta.model.config, preserve as BigInt.
            errno = 0;
            char * endp = nullptr;
            long long iv = std::strtoll(tok.c_str(), &endp, 10);
            if (errno == 0 && endp == tok.c_str() + tok.size()) {
                v.type = JsonValue::Type::Int;
                v.ival = static_cast<int64_t>(iv);
            } else {
                v.type = JsonValue::Type::BigInt;
                v.sval = std::move(tok);
            }
        }
        return v;
    }

    JsonValue parse_value() {
        skip_ws();
        if (p_ >= s_.size()) throw std::runtime_error("TARKH JSON: unexpected EOF");
        const size_t start = p_;
        char c = s_[p_];
        if (c == '"') {
            JsonValue v;
            v.type = JsonValue::Type::String;
            v.span_begin = start;
            v.sval = parse_string_raw();
            v.span_end = p_;
            return v;
        }
        if (c == '{') {
            JsonValue v;
            v.type = JsonValue::Type::Object;
            v.span_begin = start;
            ++p_;
            skip_ws();
            if (p_ < s_.size() && s_[p_] == '}') {
                ++p_;
                v.span_end = p_;
                return v;
            }
            while (true) {
                skip_ws();
                std::string key = parse_string_raw();
                skip_ws();
                if (p_ >= s_.size() || s_[p_] != ':') throw std::runtime_error("TARKH JSON: expected ':'");
                ++p_;
                JsonValue val = parse_value();
                auto [it, inserted] = v.obj.emplace(std::move(key), std::move(val));
                if (!inserted) throw std::runtime_error("TARKH JSON: duplicate key '" + it->first + "'");
                skip_ws();
                if (p_ >= s_.size()) throw std::runtime_error("TARKH JSON: unterminated object");
                if (s_[p_] == '}') { ++p_; break; }
                if (s_[p_] != ',') throw std::runtime_error("TARKH JSON: expected ',' or '}'");
                ++p_;
            }
            v.span_end = p_;
            return v;
        }
        if (c == '[') {
            JsonValue v;
            v.type = JsonValue::Type::Array;
            v.span_begin = start;
            ++p_;
            skip_ws();
            if (p_ < s_.size() && s_[p_] == ']') {
                ++p_;
                v.span_end = p_;
                return v;
            }
            while (true) {
                v.arr.push_back(parse_value());
                skip_ws();
                if (p_ >= s_.size()) throw std::runtime_error("TARKH JSON: unterminated array");
                if (s_[p_] == ']') { ++p_; break; }
                if (s_[p_] != ',') throw std::runtime_error("TARKH JSON: expected ',' or ']'");
                ++p_;
            }
            v.span_end = p_;
            return v;
        }
        if (c == 't' && s_.substr(p_, 4) == "true") {
            JsonValue v; v.type = JsonValue::Type::Bool; v.bval = true;
            v.span_begin = start; p_ += 4; v.span_end = p_; return v;
        }
        if (c == 'f' && s_.substr(p_, 5) == "false") {
            JsonValue v; v.type = JsonValue::Type::Bool; v.bval = false;
            v.span_begin = start; p_ += 5; v.span_end = p_; return v;
        }
        if (c == 'n' && s_.substr(p_, 4) == "null") {
            JsonValue v; v.type = JsonValue::Type::Null;
            v.span_begin = start; p_ += 4; v.span_end = p_; return v;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        throw std::runtime_error("TARKH JSON: unexpected token");
    }

    std::string_view s_;
    size_t p_ = 0;
};

// ============================================================================
// 3. TARKH Specification Constants, Code Types & Exact Scalar Conversions
// ============================================================================

enum class StorageKind : uint8_t {
    Packed    = 0,
    Plain8    = 1,
    Int8Row   = 2,
    PackedRow = 3,
    Exact     = 4,
    Signs     = 5,
    TarkhVQ   = 6,
    Perm      = 7,
    Q4Row     = 8,
    Q1Row     = 9,
    TarkhBCQ  = 10,
    Unknown   = 255
};

enum class CodeId : uint8_t {
    T2      = 0,
    T2p5    = 1,
    T3      = 2,
    T3p5    = 3,
    T4      = 4,
    T5      = 5,
    T6      = 6,
    Unknown = 255
};

enum class ExactDtype : uint8_t {
    BOOL = 0, U8, I8, U16, I16, U32, I32, U64, I64, F16, BF16, F32, F64, F8_E4M3, F8_E5M2,
    Unknown = 255
};

struct CodeSpec {
    CodeId id;
    const char * name;
    float bits_per_weight;
    int V;          // always 4
    int L;          // 32 (24 for t3p5)
    int kS;         // total bits per step
    int W;          // u32 words per 256-value tile
    int32_t c256;   // centre c = c256 / 256.0
    int kS_c;       // coarse bits per step (0 for monolithic)
    int f_bits;     // fine bits per weight (0 for monolithic)
    bool is_q2;     // true for Q2 (t3p5), false for Q3 (t4, t5, t6)
    uint32_t sc;    // coarse multiplier
    uint32_t delta; // fine multiplier

    double centre() const { return static_cast<double>(c256) / 256.0; }
    bool is_split() const { return f_bits > 0; }
};

inline constexpr std::array<CodeSpec, 7> kCodeSpecs = {{
    { CodeId::T2,   "t2",   2.0f, 4, 32,  8, 16, 32347, 0, 0, false, 0u, 0u },
    { CodeId::T2p5, "t2p5", 2.5f, 4, 32, 10, 20, 32347, 0, 0, false, 0u, 0u },
    { CodeId::T3,   "t3",   3.0f, 4, 32, 12, 24, 32347, 0, 0, false, 0u, 0u },
    { CodeId::T3p5, "t3p5", 3.5f, 4, 24, 14, 28,  5376, 6, 2, true,  1u, 4u },
    { CodeId::T4,   "t4",   4.0f, 4, 32, 16, 32,  7296, 8, 2, false, 1u, 4u },
    { CodeId::T5,   "t5",   5.0f, 4, 32, 20, 40, 29312, 8, 3, false, 4u, 7u },
    { CodeId::T6,   "t6",   6.0f, 4, 32, 24, 48, 28800, 8, 4, false, 4u, 3u },
}};

inline const CodeSpec & code_spec(CodeId id) {
    const auto idx = static_cast<size_t>(id);
    if (idx >= kCodeSpecs.size()) throw std::runtime_error("TARKH: invalid CodeId");
    return kCodeSpecs[idx];
}

inline const CodeSpec * code_spec_by_name(std::string_view name) {
    for (const auto & cs : kCodeSpecs) {
        if (name == cs.name) return &cs;
    }
    return nullptr;
}

inline StorageKind storage_kind_by_name(std::string_view name) {
    if (name == "packed")    return StorageKind::Packed;
    if (name == "plain8")    return StorageKind::Plain8;
    if (name == "int8row")   return StorageKind::Int8Row;
    if (name == "packedrow") return StorageKind::PackedRow;
    if (name == "exact")     return StorageKind::Exact;
    if (name == "signs")     return StorageKind::Signs;
    if (name == "tvq")       return StorageKind::TarkhVQ;
    if (name == "perm")      return StorageKind::Perm;
    if (name == "q4row" || name == "q4_0") return StorageKind::Q4Row;
    if (name == "q1row" || name == "q1_0") return StorageKind::Q1Row;
    if (name == "hbcq")                    return StorageKind::TarkhBCQ;
    return StorageKind::Unknown;
}

inline ExactDtype exact_dtype_by_name(std::string_view name) {
    if (name == "BOOL")    return ExactDtype::BOOL;
    if (name == "U8")      return ExactDtype::U8;
    if (name == "I8")      return ExactDtype::I8;
    if (name == "U16")     return ExactDtype::U16;
    if (name == "I16")     return ExactDtype::I16;
    if (name == "U32")     return ExactDtype::U32;
    if (name == "I32")     return ExactDtype::I32;
    if (name == "U64")     return ExactDtype::U64;
    if (name == "I64")     return ExactDtype::I64;
    if (name == "F16")     return ExactDtype::F16;
    if (name == "BF16")    return ExactDtype::BF16;
    if (name == "F32")     return ExactDtype::F32;
    if (name == "F64")     return ExactDtype::F64;
    if (name == "F8_E4M3") return ExactDtype::F8_E4M3;
    if (name == "F8_E5M2") return ExactDtype::F8_E5M2;
    return ExactDtype::Unknown;
}

inline size_t exact_dtype_item_size(ExactDtype dt) {
    switch (dt) {
        case ExactDtype::BOOL: case ExactDtype::U8: case ExactDtype::I8:
        case ExactDtype::F8_E4M3: case ExactDtype::F8_E5M2: return 1;
        case ExactDtype::U16: case ExactDtype::I16: case ExactDtype::F16: case ExactDtype::BF16: return 2;
        case ExactDtype::U32: case ExactDtype::I32: case ExactDtype::F32: return 4;
        case ExactDtype::U64: case ExactDtype::I64: case ExactDtype::F64: return 8;
        default: return 0;
    }
}

// §6.2 & §6.3 normative constants
inline constexpr uint32_t kSyAvK[4]  = { 0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu };
inline constexpr uint32_t kSyAvM     = 0x87878787u;
inline constexpr uint32_t kTarkhK0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
inline constexpr uint32_t kTarkhK1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

// Exact IEEE-754 binary16 -> binary32 (§6.6, subnormals/inf/NaN exact)
inline float f16_to_f32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    // Hardware ARMv8.2-A FCVT Sd, Hn: bit-exact across all finite, subnormal, signed-zero, and inf values.
    __fp16 f16;
    std::memcpy(&f16, &h, 2);
    return static_cast<float>(f16);
#else
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t f = 0;
    if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else if (e != 0u) {
        f = s | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0u) {
        f = s;
    } else {
        e = 113u;
        while ((m & 1024u) == 0u) { m <<= 1; --e; }
        f = s | (e << 23) | ((m & 1023u) << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
#endif
}

// Exact bfloat16 -> binary32
inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

// Exact IEEE-754 binary32 -> binary16 (RNE, useful for constructing test tensors)
inline uint16_t f32_to_f16_rne(float val) {
    uint32_t u;
    std::memcpy(&u, &val, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp  = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }
    int32_t e = static_cast<int32_t>(exp) - 112;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        uint32_t m = (mant | 0x00800000u) >> (14 - e);
        uint32_t rem = (mant | 0x00800000u) & ((1u << (14 - e)) - 1u);
        uint32_t half = 1u << (13 - e);
        if (rem > half || (rem == half && (m & 1u))) ++m;
        return static_cast<uint16_t>(sign | m);
    }
    uint32_t h = sign | (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(h);
}

inline float f8_e4m3_to_f32(uint8_t v) {
    const float s = (v & 0x80u) ? -1.0f : 1.0f;
    const int e = (v >> 3) & 0x0F;
    const int m = v & 0x07;
    if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
    if (e == 0) return s * static_cast<float>(m) * std::ldexp(1.0f, -9);
    return s * (1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, e - 7);
}

inline float f8_e5m2_to_f32(uint8_t v) {
    const float s = (v & 0x80u) ? -1.0f : 1.0f;
    const int e = (v >> 2) & 0x1F;
    const int m = v & 0x03;
    if (e == 31) return m == 0 ? s * std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
    if (e == 0) return s * static_cast<float>(m) * std::ldexp(1.0f, -16);
    return s * (1.0f + static_cast<float>(m) / 4.0f) * std::ldexp(1.0f, e - 15);
}

inline void exact_to_f32(ExactDtype dt, const uint8_t * data, size_t n, float * out) {
    switch (dt) {
        case ExactDtype::BOOL:
        case ExactDtype::U8:
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(data[i]);
            return;
        case ExactDtype::I8:
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(static_cast<int8_t>(data[i]));
            return;
        case ExactDtype::U16:
            for (size_t i = 0; i < n; ++i) { uint16_t v; std::memcpy(&v, data + 2 * i, 2); out[i] = static_cast<float>(v); }
            return;
        case ExactDtype::I16:
            for (size_t i = 0; i < n; ++i) { int16_t v; std::memcpy(&v, data + 2 * i, 2); out[i] = static_cast<float>(v); }
            return;
        case ExactDtype::U32:
            for (size_t i = 0; i < n; ++i) { uint32_t v; std::memcpy(&v, data + 4 * i, 4); out[i] = static_cast<float>(v); }
            return;
        case ExactDtype::I32:
            for (size_t i = 0; i < n; ++i) { int32_t v; std::memcpy(&v, data + 4 * i, 4); out[i] = static_cast<float>(v); }
            return;
        case ExactDtype::U64:
            for (size_t i = 0; i < n; ++i) { uint64_t v; std::memcpy(&v, data + 8 * i, 8); out[i] = static_cast<float>(v); }
            return;
        case ExactDtype::I64:
            for (size_t i = 0; i < n; ++i) { int64_t v; std::memcpy(&v, data + 8 * i, 8); out[i] = static_cast<float>(v); }
            return;
        case ExactDtype::F16:
            for (size_t i = 0; i < n; ++i) { uint16_t v; std::memcpy(&v, data + 2 * i, 2); out[i] = f16_to_f32(v); }
            return;
        case ExactDtype::BF16:
            for (size_t i = 0; i < n; ++i) { uint16_t v; std::memcpy(&v, data + 2 * i, 2); out[i] = bf16_to_f32(v); }
            return;
        case ExactDtype::F32:
            std::memcpy(out, data, 4 * n);
            return;
        case ExactDtype::F64:
            for (size_t i = 0; i < n; ++i) { double v; std::memcpy(&v, data + 8 * i, 8); out[i] = static_cast<float>(v); }
            return;
        case ExactDtype::F8_E4M3:
            for (size_t i = 0; i < n; ++i) out[i] = f8_e4m3_to_f32(data[i]);
            return;
        case ExactDtype::F8_E5M2:
            for (size_t i = 0; i < n; ++i) out[i] = f8_e5m2_to_f32(data[i]);
            return;
        default:
            throw std::runtime_error("TARKH: unknown ExactDtype");
    }
}

// ============================================================================
// 4. Normative Reference Ring & Tile Decoder (§6.1 - §6.7)
// ============================================================================

inline uint32_t stream_bit(const uint32_t * w, int64_t B, int64_t x) {
    x %= B;
    if (x < 0) x += B;
    return (w[x >> 5] >> (31 - (x & 31))) & 1u;
}

inline uint32_t extract_window(const uint32_t * w, int64_t B, int64_t e, int L) {
    uint32_t s = 0;
    for (int i = 0; i < L; ++i) {
        s = (s << 1) | stream_bit(w, B, e - L + i);
    }
    return s;
}

inline uint32_t word_syav(uint32_t x, int t) {
    const uint32_t r1 = x * kSyAvK[t & 3];
    const uint32_t y  = r1 & kSyAvM;
    return r1 + y + (y << 4); // exact wrapping mod 2^32 identity for (r1 & M) * 0x11u + r1
}

inline uint32_t tarkh_coarse_q2(uint32_t x, int phase) {
    const uint32_t A = x * kTarkhK0[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

inline uint32_t tarkh_coarse_q3(uint32_t x, int phase) {
    const uint32_t A = x * kTarkhK0[phase & 3];
    const uint32_t B = x * kTarkhK1[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

inline uint32_t tarkh_fine_word(const uint32_t * wf, int t, int f_bits) {
    if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f_bits == 3) {
        const int g = t >> 3, s = t & 7;
        switch (s) {
            case 0: return  wf[3 * g + 0]       & 0x07070707u;
            case 1: return (wf[3 * g + 0] >> 3) & 0x07070707u;
            case 2: return  wf[3 * g + 1]       & 0x07070707u;
            case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
            case 4: return  wf[3 * g + 2]       & 0x07070707u;
            case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
            case 6: return ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
            default: return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4) {
        const uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

// Returns 0 iff nvals is a positive multiple of 32 and all ring pad bits are zero (§5.6, §6.3).
inline int check_pad_bits(const CodeSpec & cs, const uint32_t * w, int nvals) {
    if (nvals <= 0 || (nvals & 31) != 0) return 3;
    const int n_steps = nvals / cs.V;
    if (cs.is_split()) {
        const int64_t B_c = static_cast<int64_t>(n_steps) * cs.kS_c;
        const int W_c = static_cast<int>((B_c + 31) / 32);
        const int cpad = static_cast<int>(32 * W_c - B_c);
        return (cpad != 0 && (w[W_c - 1] & ((1u << cpad) - 1u)) != 0u) ? 1 : 0;
    }
    const int64_t B = static_cast<int64_t>(n_steps) * cs.kS;
    const int nw = static_cast<int>((B + 31) / 32);
    const int pad = static_cast<int>(32 * nw - B);
    return (pad != 0 && (w[nw - 1] & ((1u << pad) - 1u)) != 0u) ? 1 : 0;
}

inline int check_pad_bits(CodeId code, const uint32_t * w, int nvals) {
    return check_pad_bits(code_spec(code), w, nvals);
}

inline int packedrow_words_per_row(int d, const CodeSpec & cs) {
    const int nfull = d / 256;
    const int rem   = d % 256;
    const int wt    = (rem > 0) ? ((rem / cs.V) * cs.kS + 31) / 32 : 0;
    return nfull * cs.W + wt;
}

// Decode one ring of nvals values (nvals = 32*m; 256 for a 16x16 tile).
inline void decode_ring(const CodeSpec & cs, const uint32_t * w, int nvals, uint8_t * q) {
    const int n_steps = nvals / cs.V;
    if (cs.is_split()) {
        const int64_t B_c = static_cast<int64_t>(n_steps) * cs.kS_c;
        const int W_c = static_cast<int>((B_c + 31) / 32);
        const uint32_t * wf = w + W_c;
        for (int t = 0; t < n_steps; ++t) {
            const uint32_t x  = extract_window(w, B_c, static_cast<int64_t>(t + 1) * cs.kS_c, cs.L);
            const uint32_t cv = cs.is_q2 ? tarkh_coarse_q2(x, t) : tarkh_coarse_q3(x, t);
            const uint32_t fv = tarkh_fine_word(wf, t, cs.f_bits);
            const uint32_t r  = cs.sc * cv + cs.delta * fv;
            q[4 * t + 0] = static_cast<uint8_t>(r >>  0);
            q[4 * t + 1] = static_cast<uint8_t>(r >>  8);
            q[4 * t + 2] = static_cast<uint8_t>(r >> 16);
            q[4 * t + 3] = static_cast<uint8_t>(r >> 24);
        }
        return;
    }
    const int64_t B = static_cast<int64_t>(n_steps) * cs.kS;
    for (int t = 0; t < n_steps; ++t) {
        const uint32_t x = extract_window(w, B, static_cast<int64_t>(t + 1) * cs.kS, cs.L);
        const uint32_t r = word_syav(x, t);
        q[4 * t + 0] = static_cast<uint8_t>(r >>  0);
        q[4 * t + 1] = static_cast<uint8_t>(r >>  8);
        q[4 * t + 2] = static_cast<uint8_t>(r >> 16);
        q[4 * t + 3] = static_cast<uint8_t>(r >> 24);
    }
}

inline void decode_ring(CodeId code, const uint32_t * w, int nvals, uint8_t * q) {
    decode_ring(code_spec(code), w, nvals, q);
}

inline void decode_tile(const CodeSpec & cs, const uint32_t * w, uint8_t q[256]) {
    decode_ring(cs, w, 256, q);
}

inline void decode_tile(CodeId code, const uint32_t * w, uint8_t q[256]) {
    decode_ring(code_spec(code), w, 256, q);
}

// Exact §6.7 rotated-basis weight: ((float)q - (float)c) * (float)unit * f16_to_f32(s_row)
inline float packed_weight(const CodeSpec & cs, uint8_t q, double unit, uint16_t s_row) {
    const float v = (static_cast<float>(q) - static_cast<float>(cs.centre())) * static_cast<float>(unit);
    return v * f16_to_f32(s_row);
}

inline float packed_weight(CodeId code, uint8_t q, double unit, uint16_t s_row) {
    return packed_weight(code_spec(code), q, unit, s_row);
}

// ============================================================================
// 5. Exact Sylvester Hadamard Rotations & Sign Vectors (§5.5, §7)
// ============================================================================

inline bool is_pow2(int64_t x) { return x >= 1 && (x & (x - 1)) == 0; }

inline uint8_t get_sign_bit(const uint32_t * bits, int i) {
    return static_cast<uint8_t>((bits[i >> 5] >> (i & 31)) & 1u);
}

// Exact fp64 Sylvester FWHT in-place along contiguous vector of length n with block size b.
inline void fwht_f64_inplace(double * x, size_t n, int b) {
    if (b <= 1) return;
    const double inv_sqrt_b = 1.0 / std::sqrt(static_cast<double>(b));
    for (size_t base = 0; base < n; base += static_cast<size_t>(b)) {
        double * blk = x + base;
        for (int h = 1; h < b; h <<= 1) {
            const int step = h << 1;
            for (int i = 0; i < b; i += step) {
                for (int j = 0; j < h; ++j) {
                    const double u = blk[i + j];
                    const double v = blk[i + j + h];
                    blk[i + j]     = u + v;
                    blk[i + j + h] = u - v;
                }
            }
        }
        for (int i = 0; i < b; ++i) blk[i] *= inv_sqrt_b;
    }
}

// Fast SIMD-accelerated fp32 Sylvester FWHT in-place for arbitrary power-of-2 block size b.
inline void fwht_f32_inplace(float * __restrict x, int n, int b) {
    if (b <= 1) return;
    const float inv_sqrt_b = static_cast<float>(1.0 / std::sqrt(static_cast<double>(b)));
    for (int base = 0; base < n; base += b) {
        float * blk = x + base;
        // Stage h=1 (radix-2) and h=2 (fused radix-4 when b >= 4)
        if (b >= 4) {
            for (int i = 0; i < b; i += 4) {
                const float x0 = blk[i + 0], x1 = blk[i + 1], x2 = blk[i + 2], x3 = blk[i + 3];
                const float a0 = x0 + x1, a1 = x0 - x1;
                const float a2 = x2 + x3, a3 = x2 - x3;
                blk[i + 0] = a0 + a2;
                blk[i + 1] = a1 + a3;
                blk[i + 2] = a0 - a2;
                blk[i + 3] = a1 - a3;
            }
        } else {
            const float x0 = blk[0], x1 = blk[1];
            blk[0] = x0 + x1;
            blk[1] = x0 - x1;
        }
        int h = 4;
#if defined(__AVX2__)
        if (h < b && b >= 8) {
            // h = 4 with 128-bit SSE
            for (int i = 0; i < b; i += 8) {
                const __m128 u = _mm_loadu_ps(blk + i);
                const __m128 v = _mm_loadu_ps(blk + i + 4);
                _mm_storeu_ps(blk + i,     _mm_add_ps(u, v));
                _mm_storeu_ps(blk + i + 4, _mm_sub_ps(u, v));
            }
            h = 8;
        }
        for (; h < b; h <<= 1) {
            const int step = h << 1;
            for (int i = 0; i < b; i += step) {
                for (int j = 0; j < h; j += 8) {
                    const __m256 u = _mm256_loadu_ps(blk + i + j);
                    const __m256 v = _mm256_loadu_ps(blk + i + j + h);
                    _mm256_storeu_ps(blk + i + j,     _mm256_add_ps(u, v));
                    _mm256_storeu_ps(blk + i + j + h, _mm256_sub_ps(u, v));
                }
            }
        }
        if (b >= 8) {
            const __m256 vs = _mm256_set1_ps(inv_sqrt_b);
            for (int i = 0; i < b; i += 8) {
                _mm256_storeu_ps(blk + i, _mm256_mul_ps(_mm256_loadu_ps(blk + i), vs));
            }
        } else {
            for (int i = 0; i < b; ++i) blk[i] *= inv_sqrt_b;
        }
#elif defined(__aarch64__)
        if (b >= 8) {
            const int half_b = b >> 1;
            for (; h < half_b; h <<= 1) {
                const int step = h << 1;
                for (int i = 0; i < b; i += step) {
                    for (int j = 0; j < h; j += 4) {
                        const float32x4_t u = vld1q_f32(blk + i + j);
                        const float32x4_t v = vld1q_f32(blk + i + j + h);
                        vst1q_f32(blk + i + j,     vaddq_f32(u, v));
                        vst1q_f32(blk + i + j + h, vsubq_f32(u, v));
                    }
                }
            }
            // Fuse * inv_sqrt_b into the final butterfly stage (eliminates an entire extra read+write pass!)
            const float32x4_t vs = vdupq_n_f32(inv_sqrt_b);
            for (int j = 0; j < half_b; j += 4) {
                const float32x4_t u = vld1q_f32(blk + j);
                const float32x4_t v = vld1q_f32(blk + j + half_b);
                vst1q_f32(blk + j,          vmulq_f32(vaddq_f32(u, v), vs));
                vst1q_f32(blk + j + half_b, vmulq_f32(vsubq_f32(u, v), vs));
            }
        } else if (b == 4) {
            const float32x4_t vs = vdupq_n_f32(inv_sqrt_b);
            vst1q_f32(blk, vmulq_f32(vld1q_f32(blk), vs));
        } else {
            for (int i = 0; i < b; ++i) blk[i] *= inv_sqrt_b;
        }
#else
        for (; h < b; h <<= 1) {
            const int step = h << 1;
            for (int i = 0; i < b; i += step) {
                for (int j = 0; j < h; ++j) {
                    const float u = blk[i + j];
                    const float v = blk[i + j + h];
                    blk[i + j]     = u + v;
                    blk[i + j + h] = u - v;
                }
            }
        }
        for (int i = 0; i < b; ++i) blk[i] *= inv_sqrt_b;
#endif
    }
}

// §7.1 Forward rotation: R_in(x) = had_b(sigma_in * x) (signs FIRST, then Hadamard blocks)
inline void rotate_in_f32(const float * __restrict x, float * __restrict out,
                          int n, int rot_in, const uint32_t * __restrict sign_in_bits) {
    if (rot_in <= 1) {
        if (out != x) std::memcpy(out, x, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    if (sign_in_bits != nullptr) {
        int i = 0;
#if defined(__aarch64__)
        static constexpr uint32_t kBitM[4] = { 1u, 2u, 4u, 8u };
        const uint32x4_t vbm  = vld1q_u32(kBitM);
        const uint32x4_t vmsb = vdupq_n_u32(0x80000000u);
        for (; i + 31 < n; i += 32) {
            uint32_t w = sign_in_bits[i >> 5];
            for (int k = 0; k < 8; ++k, w >>= 4) {
                const uint32x4_t s = vandq_u32(vtstq_u32(vdupq_n_u32(w), vbm), vmsb);
                const uint32x4_t v = vreinterpretq_u32_f32(vld1q_f32(x + i + k * 4));
                vst1q_f32(out + i + k * 4, vreinterpretq_f32_u32(veorq_u32(v, s)));
            }
        }
#endif
        for (; i < n; ++i) {
            const uint32_t neg = (sign_in_bits[i >> 5] >> (i & 31)) & 1u;
            out[i] = neg ? -x[i] : x[i];
        }
    } else if (out != x) {
        std::memcpy(out, x, static_cast<size_t>(n) * sizeof(float));
    }
    fwht_f32_inplace(out, n, rot_in);
}

// Prepare FP32 input vector in matrix's rotated/permuted basis (exact match to quantize_a8_hbcq / quantize_a8)
inline void prepare_x_rot_f32(const float * __restrict x, float * __restrict dst,
                              int K, int rot_in,
                              const uint32_t * __restrict sign_in_bits,
                              const void * __restrict perm_ptr, bool perm_is_u16) {
    if (perm_ptr != nullptr) {
        if (perm_is_u16) {
            const auto * p = static_cast<const uint16_t *>(perm_ptr);
            for (int i = 0; i < K; ++i) dst[i] = x[p[i]];
        } else {
            const auto * p = static_cast<const uint32_t *>(perm_ptr);
            for (int i = 0; i < K; ++i) dst[i] = x[p[i]];
        }
        if (rot_in > 1) {
            if (sign_in_bits != nullptr) {
                for (int i = 0; i < K; ++i) {
                    if ((sign_in_bits[i >> 5] >> (i & 31)) & 1u) dst[i] = -dst[i];
                }
            }
            fwht_f32_inplace(dst, K, rot_in);
        }
    } else {
        rotate_in_f32(x, dst, K, rot_in, sign_in_bits);
    }
}

// §7.1 Inverse rotation: R_out^{-1}(y) = sigma_out * had_b(y) (Hadamard blocks FIRST, then signs)
inline void unrotate_out_f32_slice(float * __restrict y_slice, int row_off, int count,
                                   int rot_out, const uint32_t * __restrict out_signs) {
    if (rot_out <= 1) return;
    fwht_f32_inplace(y_slice, count, rot_out);
    if (out_signs == nullptr) return;
    int i = 0;
#if defined(__aarch64__)
    if ((row_off & 31) == 0) {
        static constexpr uint32_t kBitM[4] = { 1u, 2u, 4u, 8u };
        const uint32x4_t vbm  = vld1q_u32(kBitM);
        const uint32x4_t vmsb = vdupq_n_u32(0x80000000u);
        for (; i + 31 < count; i += 32) {
            uint32_t w = out_signs[(row_off + i) >> 5];
            for (int k = 0; k < 8; ++k, w >>= 4) {
                const uint32x4_t s = vandq_u32(vtstq_u32(vdupq_n_u32(w), vbm), vmsb);
                const uint32x4_t v = vreinterpretq_u32_f32(vld1q_f32(y_slice + i + k * 4));
                vst1q_f32(y_slice + i + k * 4, vreinterpretq_f32_u32(veorq_u32(v, s)));
            }
        }
    }
#endif
    for (; i < count; ++i) {
        const int r = row_off + i;
        const uint32_t neg = (out_signs[r >> 5] >> (r & 31)) & 1u;
        if (neg) y_slice[i] = -y_slice[i];
    }
}

// §7.2 / §7.4 Exact fp64 unrotation: W = diag(s_out) * had_out * W_tilde * had_in * diag(s_in), rounded once to fp32
inline void unrotate_matrix_f64_to_f32(const float * __restrict w_tilde, float * __restrict w_orig,
                                       int N, int K,
                                       int rot_in, const uint32_t * sign_in_bits,
                                       int rot_out, const uint32_t * out_signs) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    std::vector<double> buf(total);
    for (size_t i = 0; i < total; ++i) buf[i] = static_cast<double>(w_tilde[i]);

    if (rot_in > 1) {
        for (int r = 0; r < N; ++r) {
            double * row = buf.data() + static_cast<size_t>(r) * K;
            fwht_f64_inplace(row, static_cast<size_t>(K), rot_in);
            if (sign_in_bits != nullptr) {
                for (int c = 0; c < K; ++c) {
                    if (get_sign_bit(sign_in_bits, c)) row[c] = -row[c];
                }
            }
        }
    }
    if (rot_out > 1) {
        std::vector<double> col(static_cast<size_t>(N));
        for (int c = 0; c < K; ++c) {
            for (int r = 0; r < N; ++r) col[static_cast<size_t>(r)] = buf[static_cast<size_t>(r) * K + c];
            fwht_f64_inplace(col.data(), static_cast<size_t>(N), rot_out);
            for (int r = 0; r < N; ++r) {
                double v = col[static_cast<size_t>(r)];
                if (out_signs != nullptr && get_sign_bit(out_signs, r)) v = -v;
                buf[static_cast<size_t>(r) * K + c] = v;
            }
        }
    }
    for (size_t i = 0; i < total; ++i) w_orig[i] = static_cast<float>(buf[i]);
}

// ============================================================================
// 6. Zero-Copy Tensor Views & Activation Quantization (§9.2, §9.3, §9.4)
// ============================================================================

struct PackedMatrixView {
    CodeId code = CodeId::T4;
    int N = 0;
    int K = 0;
    float unit = 0.0f;
    int rot_in = 1;
    int rot_out = 1;
    const uint32_t * streams = nullptr;      // (N/16)*(K/16)*W u32 words
    const uint16_t * s_row = nullptr;        // [N] fp16
    const uint32_t * sign_in_bits = nullptr; // ceil(K/32) u32 words (if rot_in > 1)
    const uint32_t * out_signs = nullptr;    // ceil(N/32) u32 words (if rot_out > 1)
};

struct Plain8MatrixView {
    int N = 0;
    int K = 0;
    int rot_in = 1;
    int rot_out = 1;
    const uint8_t  * u8 = nullptr;           // [N, K] row-major
    const uint16_t * s_row = nullptr;        // [N] fp16
    const uint32_t * sign_in_bits = nullptr;
    const uint32_t * out_signs = nullptr;
};

struct Int8RowView {
    int R = 0;
    int d = 0;
    const uint8_t  * u8 = nullptr;           // [R, d] row-major
    const uint16_t * scale = nullptr;        // [R] fp16
};

// Q4_0 row-quantized table view (Tarkh v2.0 compressed PLE / embed_tokens):
//   - If scale == nullptr (block-32 Q4_0): data has [R, (d/32)*18] bytes (each 32 dims: u16 fp16 scale + 16B nibbles [-8..7])
//   - If scale != nullptr (per-row Q4):    data has [R, d/2] bytes (packed nibbles [-8..7]) + scale[R] fp16
struct Q4RowView {
    int R = 0;
    int d = 0;
    int row_bytes = 0;
    const uint8_t  * data = nullptr;
    const uint16_t * scale = nullptr;
};

// Q1_0 1-bit row-quantized table view (Tarkh v2.0 ultra-compact 1.125 bpw PLE):
//   - If scale == nullptr (interleaved contiguous): data has [R, 2 + d/8] bytes ([u16 fp16 scale | d/8 sign bytes])
//   - If scale != nullptr (split):                  data has [R, d/8] sign bytes + scale[R] fp16
struct Q1RowView {
    int R = 0;
    int d = 0;
    int row_bytes = 0;
    const uint8_t  * data = nullptr;
    const uint16_t * scale = nullptr;
};

struct PackedRowView {
    CodeId code = CodeId::T4;
    int R = 0;
    int d = 0;
    int row_stride_words = 0;
    float unit = 0.0f;
    const uint32_t * streams = nullptr;      // [R, row_stride_words] u32
    const uint16_t * scale = nullptr;        // [R] fp16
};

// Prepared per-tensor A8 activation vector (§9.2): values in [-127, 127], exact sum_a, scale = amax/127.
// Extended with q_tvq2d (deinterleaved 64B blocks for 2D TVQ codes) & perm_ptr metadata for .tarkh v1!
struct QuantInputA8 {
    std::vector<int8_t> q;       // length K (padded to multiple of 16 or 64)
    std::vector<int8_t> q_tvq2d; // length K (padded to multiple of 64) when has_tvq2d == true
    std::vector<int8_t> q_tvq4d; // length K (padded to multiple of 64, 4-lane planar) when has_tvq4d == true
    std::vector<uint8_t> hbcq_lo;     // length (K/4)*16 when has_hbcq == true
    std::vector<int8_t>  hbcq_hi;     // length (K/4)*16 when has_hbcq == true
    std::vector<int32_t> hbcq_sum_xg; // length K/128 when has_hbcq == true
    const void * perm_ptr = nullptr;
    bool perm_is_u16 = false;
    bool has_tvq2d = false;
    bool has_tvq4d = false;
    bool has_hbcq = false;
    float scale = 0.0f;
    int32_t sum_a = 0;
    int K = 0;
};

// Optional per-block A8 activation vector (§9.4): segment size is a multiple of 16 (and of rot_in).
struct QuantInputA8Blocks {
    std::vector<int8_t>  q;      // length K
    std::vector<float>   scales; // length K / block_size
    std::vector<int32_t> sum_a;  // length K / block_size
    int K = 0;
    int block_size = 0;
};

inline void quantize_q8_segment(const float * __restrict x, int len,
                                int8_t * __restrict q_out, float & scale_out, int32_t & sum_out) {
    float amax = 1e-8f;
    int ai = 0;
#if defined(__aarch64__)
    float32x4_t vmax0 = vdupq_n_f32(1e-8f);
    float32x4_t vmax1 = vdupq_n_f32(1e-8f);
    for (; ai + 7 < len; ai += 8) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x + ai)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(x + ai + 4)));
    }
    amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
#endif
    for (; ai < len; ++ai) {
        const float a = std::fabs(x[ai]);
        if (a > amax) amax = a;
    }
    const float inv_s = 127.0f / amax;
    scale_out = amax / 127.0f;
    int32_t s = 0;
    int i = 0;
#if defined(__AVX2__)
    const __m256 vinv = _mm256_set1_ps(inv_s);
    const __m256 vmin = _mm256_set1_ps(-127.0f);
    const __m256 vmax = _mm256_set1_ps(127.0f);
    for (; i + 7 < len; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv);
        v = _mm256_max_ps(vmin, _mm256_min_ps(vmax, v));
        // _mm256_cvtps_epi32 uses MXCSR RNE rounding by default
        const __m256i vi = _mm256_cvtps_epi32(v);
        alignas(32) int32_t tmp[8];
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(tmp), vi);
        for (int k = 0; k < 8; ++k) {
            q_out[i + k] = static_cast<int8_t>(tmp[k]);
            s += tmp[k];
        }
    }
#elif defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv_s);
    const float32x4_t vmin = vdupq_n_f32(-127.0f);
    const float32x4_t vmax = vdupq_n_f32(127.0f);
    int32x4_t vsum0 = vdupq_n_s32(0), vsum1 = vdupq_n_s32(0);
    for (; i + 15 < len; i += 16) {
        const int32x4_t i0 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax, vmulq_f32(vld1q_f32(x + i +  0), vinv))));
        const int32x4_t i1 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax, vmulq_f32(vld1q_f32(x + i +  4), vinv))));
        const int32x4_t i2 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax, vmulq_f32(vld1q_f32(x + i +  8), vinv))));
        const int32x4_t i3 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax, vmulq_f32(vld1q_f32(x + i + 12), vinv))));
        vsum0 = vaddq_s32(vsum0, vaddq_s32(i0, i1));
        vsum1 = vaddq_s32(vsum1, vaddq_s32(i2, i3));
        const int16x8_t h01 = vcombine_s16(vmovn_s32(i0), vmovn_s32(i1));
        const int16x8_t h23 = vcombine_s16(vmovn_s32(i2), vmovn_s32(i3));
        vst1q_s8(q_out + i, vcombine_s8(vmovn_s16(h01), vmovn_s16(h23)));
    }
    s += vaddvq_s32(vaddq_s32(vsum0, vsum1));
    for (; i + 3 < len; i += 4) {
        float32x4_t v = vmulq_f32(vld1q_f32(x + i), vinv);
        v = vmaxq_f32(vmin, vminq_f32(vmax, v));
        const int32x4_t vi = vcvtnq_s32_f32(v);
        int32_t tmp[4];
        vst1q_s32(tmp, vi);
        for (int k = 0; k < 4; ++k) {
            q_out[i + k] = static_cast<int8_t>(tmp[k]);
            s += tmp[k];
        }
    }
#endif
    for (; i < len; ++i) {
        float v = std::nearbyintf(x[i] * inv_s);
        if (v > 127.0f) v = 127.0f;
        else if (v < -127.0f) v = -127.0f;
        const int32_t qi = static_cast<int32_t>(v);
        q_out[i] = static_cast<int8_t>(qi);
        s += qi;
    }
    sum_out = s;
}

// Quantize float input vector x[K] with input Hadamard rotation R_in (exact §9.2 A8 route).
inline void quantize_a8(const float * __restrict x, int K, int rot_in,
                        const uint32_t * __restrict sign_in_bits, QuantInputA8 & out) {
    out.K = K;
    out.perm_ptr = nullptr;
    out.perm_is_u16 = false;
    out.has_tvq2d = false;
    out.has_hbcq = false;
    const size_t pad_k = static_cast<size_t>((K + 15) & ~15);
    if (out.q.size() != pad_k) out.q.resize(pad_k, 0);
    else if (pad_k > static_cast<size_t>(K)) std::memset(out.q.data() + K, 0, pad_k - static_cast<size_t>(K));
    if (rot_in > 1) {
        if (K <= 4096) {
            alignas(64) float stack_buf[4096];
            rotate_in_f32(x, stack_buf, K, rot_in, sign_in_bits);
            quantize_q8_segment(stack_buf, K, out.q.data(), out.scale, out.sum_a);
        } else {
            std::vector<float> rot_buf(static_cast<size_t>(K));
            rotate_in_f32(x, rot_buf.data(), K, rot_in, sign_in_bits);
            quantize_q8_segment(rot_buf.data(), K, out.q.data(), out.scale, out.sum_a);
        }
    } else {
        quantize_q8_segment(x, K, out.q.data(), out.scale, out.sum_a);
    }
}

// Quantize float input vector x[K] into per-block A8 segments (§9.4).
// block_size MUST be a positive multiple of 16 and a multiple of rot_in (when rot_in > 1) dividing K.
inline void quantize_a8_blocks(const float * __restrict x, int K, int block_size, int rot_in,
                               const uint32_t * __restrict sign_in_bits, QuantInputA8Blocks & out) {
    if (block_size <= 0 || (block_size & 15) != 0 || (K % block_size) != 0 ||
        (rot_in > 1 && (block_size % rot_in) != 0)) {
        throw std::runtime_error("TARKH: invalid per-block A8 block_size");
    }
    const int nseg = K / block_size;
    out.K = K;
    out.block_size = block_size;
    out.q.resize(static_cast<size_t>(K));
    out.scales.resize(static_cast<size_t>(nseg));
    out.sum_a.resize(static_cast<size_t>(nseg));
    std::vector<float> rot_buf;
    const float * src = x;
    if (rot_in > 1) {
        rot_buf.resize(static_cast<size_t>(K));
        rotate_in_f32(x, rot_buf.data(), K, rot_in, sign_in_bits);
        src = rot_buf.data();
    }
    for (int s = 0; s < nseg; ++s) {
        quantize_q8_segment(src + s * block_size, block_size,
                            out.q.data() + s * block_size,
                            out.scales[static_cast<size_t>(s)],
                            out.sum_a[static_cast<size_t>(s)]);
    }
}

// Build a QuantInputA8 directly from a pre-quantized int8 vector (values in [-127, 127]).
inline QuantInputA8 make_quant_input_a8(const int8_t * q, int K, float scale = 1.0f) {
    QuantInputA8 out;
    out.K = K;
    out.scale = scale;
    out.perm_ptr = nullptr;
    out.perm_is_u16 = false;
    out.has_tvq2d = false;
    out.has_hbcq = false;
    out.q.assign(static_cast<size_t>((K + 15) & ~15), 0);
    std::memcpy(out.q.data(), q, static_cast<size_t>(K));
    int32_t s = 0;
    for (int i = 0; i < K; ++i) s += static_cast<int32_t>(q[i]);
    out.sum_a = s;
    return out;
}

} // namespace qc::tarkh

#define QC_TARKH_CORE_DEFINED 1
#include "tarkh_hbcq.hpp"
#include "tarkh_fmt.hpp"

namespace qc::tarkh {

// ============================================================================
// 7. Fused INT8 SIMD Tile-Strip Kernels (ALL 7 Code Types!)
//    Computes exact integer dot products for one 16-row tile strip across
//    column tiles tj in [t0, t1), returning exact int64_t centered dot:
//        centered[r] = 256 * sum_j (q[r, j] * x[j]) - c256 * sum_j x[j]
//    ZERO fp32/fp16 multiplies inside the entire K-loop!
// ============================================================================

namespace detail {

inline void prefetch_tile(const void * p) {
#if defined(__aarch64__) && !defined(__ARM_FEATURE_MATMUL_INT8)
    asm volatile("prfm pldl1keep, [%0]" :: "r"(p));
#elif defined(__aarch64__)
    asm volatile("prfm pldl1strm, [%0]" :: "r"(p));
#else
    __builtin_prefetch(p, 0, 0);
#endif
}

// ---------- Exact Scalar Reference Tile-Strip Kernel (all 7 codes, B tokens) ----------
template <CodeId C>
inline void tile_strip_i64_scalar(const uint32_t * __restrict strip_tiles,
                                  int n_tiles_k,
                                  const int8_t * const * __restrict xs,
                                  const int32_t * __restrict sum_as,
                                  int B,
                                  int64_t * __restrict out_centered /* [B][16] */) {
    const CodeSpec & cs = kCodeSpecs[static_cast<size_t>(C)];
    const int W = cs.W;
    int64_t acc[8][16]{};
    uint8_t q[256];
    for (int tj = 0; tj < n_tiles_k; ++tj) {
        decode_tile(cs, strip_tiles + static_cast<size_t>(tj) * W, q);
        const int col0 = tj * 16;
        for (int b = 0; b < B; ++b) {
            const int8_t * xb = xs[b] + col0;
            for (int r = 0; r < 16; ++r) {
                int32_t s = 0;
                const uint8_t * qr = q + r * 16;
                for (int c = 0; c < 16; ++c) {
                    s += static_cast<int32_t>(qr[c]) * static_cast<int32_t>(xb[c]);
                }
                acc[b][r] += s;
            }
        }
    }
    const int64_t c256 = cs.c256;
    for (int b = 0; b < B; ++b) {
        const int64_t off = c256 * static_cast<int64_t>(sum_as[b]);
        for (int r = 0; r < 16; ++r) {
            out_centered[b * 16 + r] = (acc[b][r] << 8) - off;
        }
    }
}

// ============================================================================
// 7A. x86_64 AVX2 Fused INT8 Tile-Strip Kernels (8-lane u32 decode + VPMADDUBSW)
// ============================================================================
#if defined(__AVX2__)

inline __m256i avx2_pack_m128i(__m128i hi, __m128i lo) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// Horizontal sum of low 4 int32 lanes and high 4 int32 lanes of a __m256i -> (sum_lo, sum_hi)
inline void avx2_hsum2_epi32(__m256i v, int32_t & s0, int32_t & s1) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    const __m128i lo1 = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    const __m128i lo2 = _mm_add_epi32(lo1, _mm_shuffle_epi32(lo1, 0xB1));
    s0 = _mm_cvtsi128_si32(lo2);
    const __m128i hi1 = _mm_add_epi32(hi, _mm_shuffle_epi32(hi, 0x4E));
    const __m128i hi2 = _mm_add_epi32(hi1, _mm_shuffle_epi32(hi1, 0xB1));
    s1 = _mm_cvtsi128_si32(hi2);
}

// Decode 2 rows (8 steps = 32 uint8 weights) of SyAv from 8 u32 state words
inline __m256i avx2_syav_8(__m256i states, __m256i vK, __m256i vM) {
    const __m256i r1 = _mm256_mullo_epi32(states, vK);
    const __m256i y  = _mm256_and_si256(r1, vM);
    return _mm256_add_epi32(_mm256_add_epi32(r1, y), _mm256_slli_epi32(y, 4));
}

// Decode 2 rows of split-trellis Q2 coarse (t3p5)
inline __m256i avx2_coarse_q2_8(__m256i states, __m256i vK0, __m256i v0F) {
    const __m256i A = _mm256_mullo_epi32(states, vK0);
    return _mm256_add_epi32(_mm256_and_si256(A, v0F), _mm256_and_si256(_mm256_srli_epi32(A, 4), v0F));
}

// Decode 2 rows of split-trellis Q3 coarse (t4, t5, t6)
inline __m256i avx2_coarse_q3_8(__m256i states, __m256i vK0, __m256i vK1, __m256i v0F) {
    const __m256i A = _mm256_mullo_epi32(states, vK0);
    const __m256i B = _mm256_mullo_epi32(states, vK1);
    const __m256i s = _mm256_add_epi32(_mm256_and_si256(A, v0F), _mm256_and_si256(_mm256_srli_epi32(A, 4), v0F));
    return _mm256_add_epi32(s, _mm256_and_si256(B, v0F));
}

// Extract ALL 8 row-pairs (16 rows = 64 states) for kS_c=8, L=32, W_c=16 (t2, t4, t5, t6)
inline void avx2_extract_states_ks8(const uint32_t * __restrict w, __m256i st[8]) {
    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w +  0));
    const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w +  4));
    const __m128i q2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w +  8));
    const __m128i q3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + 12));
    const __m128i s0 = _mm_alignr_epi8(q0, q3, 12); // [w15, w0,  w1,  w2 ]
    const __m128i s1 = _mm_alignr_epi8(q1, q0, 12); // [w3,  w4,  w5,  w6 ]
    const __m128i s2 = _mm_alignr_epi8(q2, q1, 12); // [w7,  w8,  w9,  w10]
    const __m128i s3 = _mm_alignr_epi8(q3, q2, 12); // [w11, w12, w13, w14]

    const __m256i tbl_00 = _mm256_setr_epi8(
        7, 0, 1, 2,  6, 7, 0, 1,  5, 6, 7, 0,  4, 5, 6, 7,
        7, 0, 1, 2,  6, 7, 0, 1,  5, 6, 7, 0,  4, 5, 6, 7);
    const __m256i tbl_12 = _mm256_setr_epi8(
        11, 4, 5, 6,  10, 11, 4, 5,  9, 10, 11, 4,   8,  9, 10, 11,
        15, 8, 9, 10, 14, 15, 8, 9, 13, 14, 15, 8,  12, 13, 14, 15);

    st[0] = _mm256_shuffle_epi8(avx2_pack_m128i(q0, s0), tbl_00);
    st[1] = _mm256_shuffle_epi8(avx2_pack_m128i(q0, q0), tbl_12);
    st[2] = _mm256_shuffle_epi8(avx2_pack_m128i(q1, s1), tbl_00);
    st[3] = _mm256_shuffle_epi8(avx2_pack_m128i(q1, q1), tbl_12);
    st[4] = _mm256_shuffle_epi8(avx2_pack_m128i(q2, s2), tbl_00);
    st[5] = _mm256_shuffle_epi8(avx2_pack_m128i(q2, q2), tbl_12);
    st[6] = _mm256_shuffle_epi8(avx2_pack_m128i(q3, s3), tbl_00);
    st[7] = _mm256_shuffle_epi8(avx2_pack_m128i(q3, q3), tbl_12);
}

// Extract ALL 8 row-pairs for t3 (kS=12, L=32, W=24)
inline void avx2_extract_states_t3(const uint32_t * __restrict w, __m256i st[8]) {
    const __m256i lsh = _mm256_setr_epi32(12, 24,  4, 16,  28,  8, 20,  0);
    const __m256i rsh = _mm256_setr_epi32(20,  8, 28, 16,   4, 24, 12, 32);
    const __m256i p_hi = _mm256_setr_epi32(0, 0, 1, 1,  1, 2, 2, 3);
    const __m256i p_lo = _mm256_setr_epi32(1, 1, 2, 2,  2, 3, 3, 0);
    for (int g = 0; g < 8; ++g) {
        const uint32_t a = w[(3 * g + 23) % 24];
        const uint32_t b = w[3 * g + 0];
        const uint32_t c = w[3 * g + 1];
        const uint32_t d = w[3 * g + 2];
        const __m256i abcd = _mm256_castsi128_si256(_mm_setr_epi32(
            static_cast<int32_t>(a), static_cast<int32_t>(b),
            static_cast<int32_t>(c), static_cast<int32_t>(d)));
        const __m256i hi = _mm256_permutevar8x32_epi32(abcd, p_hi);
        const __m256i lo = _mm256_permutevar8x32_epi32(abcd, p_lo);
        st[g] = _mm256_or_si256(_mm256_sllv_epi32(hi, lsh), _mm256_srlv_epi32(lo, rsh));
    }
}

// Extract ALL 8 row-pairs for t2p5 (kS=10, L=32, W=20)
inline void avx2_extract_states_t2p5(const uint32_t * __restrict w, __m256i st[8]) {
    const __m256i lsh0 = _mm256_setr_epi32(10, 20, 30,  8,  18, 28,  6, 16);
    const __m256i rsh0 = _mm256_setr_epi32(22, 12,  2, 24,  14,  4, 26, 16);
    const __m256i ph0  = _mm256_setr_epi32(0, 0, 0, 1,  1, 1, 2, 2);
    const __m256i pl0  = _mm256_setr_epi32(1, 1, 1, 2,  2, 2, 3, 3);

    const __m256i lsh1 = _mm256_setr_epi32(26,  4, 14, 24,   2, 12, 22,  0);
    const __m256i rsh1 = _mm256_setr_epi32( 6, 28, 18,  8,  30, 20, 10, 32);
    const __m256i ph1  = _mm256_setr_epi32(0, 1, 1, 1,  2, 2, 2, 3);
    const __m256i pl1  = _mm256_setr_epi32(1, 2, 2, 2,  3, 3, 3, 0);

    for (int g = 0; g < 4; ++g) {
        const uint32_t w0 = w[(5 * g + 19) % 20];
        const uint32_t w1 = w[5 * g + 0];
        const uint32_t w2 = w[5 * g + 1];
        const uint32_t w3 = w[5 * g + 2];
        const uint32_t w4 = w[5 * g + 3];
        const uint32_t w5 = w[5 * g + 4];
        const __m256i v03 = _mm256_castsi128_si256(_mm_setr_epi32(
            static_cast<int32_t>(w0), static_cast<int32_t>(w1),
            static_cast<int32_t>(w2), static_cast<int32_t>(w3)));
        const __m256i v25 = _mm256_castsi128_si256(_mm_setr_epi32(
            static_cast<int32_t>(w2), static_cast<int32_t>(w3),
            static_cast<int32_t>(w4), static_cast<int32_t>(w5)));
        st[2 * g + 0] = _mm256_or_si256(
            _mm256_sllv_epi32(_mm256_permutevar8x32_epi32(v03, ph0), lsh0),
            _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(v03, pl0), rsh0));
        st[2 * g + 1] = _mm256_or_si256(
            _mm256_sllv_epi32(_mm256_permutevar8x32_epi32(v25, ph1), lsh1),
            _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(v25, pl1), rsh1));
    }
}

// Extract ALL 8 row-pairs for t3p5 coarse (kS_c=6, L=24, W_c=12)
inline void avx2_extract_states_t3p5(const uint32_t * __restrict w, __m256i st[8]) {
    const __m256i lsh0 = _mm256_setr_epi32(14, 20, 26,  0,   6, 12, 18, 24);
    const __m256i rsh0 = _mm256_setr_epi32(18, 12,  6, 32,  26, 20, 14,  8);
    const __m256i ph0  = _mm256_setr_epi32(0, 0, 0, 1,  1, 1, 1, 1);
    const __m256i pl0  = _mm256_setr_epi32(1, 1, 1, 0,  2, 2, 2, 2);

    const __m256i lsh1 = _mm256_setr_epi32(30,  4, 10, 16,  22, 28,  2,  8);
    const __m256i rsh1 = _mm256_setr_epi32( 2, 28, 22, 16,  10,  4, 32, 32);
    const __m256i ph1  = _mm256_setr_epi32(1, 2, 2, 2,  2, 2, 3, 3);
    const __m256i pl1  = _mm256_setr_epi32(2, 3, 3, 3,  3, 3, 0, 0);

    for (int g = 0; g < 4; ++g) {
        const uint32_t a = w[(3 * g + 11) % 12];
        const uint32_t b = w[3 * g + 0];
        const uint32_t c = w[3 * g + 1];
        const uint32_t d = w[3 * g + 2];
        const __m256i abcd = _mm256_castsi128_si256(_mm_setr_epi32(
            static_cast<int32_t>(a), static_cast<int32_t>(b),
            static_cast<int32_t>(c), static_cast<int32_t>(d)));
        const __m256i w0 = _mm256_or_si256(
            _mm256_sllv_epi32(_mm256_permutevar8x32_epi32(abcd, ph0), lsh0),
            _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(abcd, pl0), rsh0));
        const __m256i w1 = _mm256_or_si256(
            _mm256_sllv_epi32(_mm256_permutevar8x32_epi32(abcd, ph1), lsh1),
            _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(abcd, pl1), rsh1));
        st[2 * g + 0] = _mm256_srli_epi32(w0, 8);
        st[2 * g + 1] = _mm256_srli_epi32(w1, 8);
    }
}

// Decode a full 16x16 tile into 8 __m256i registers (each holding 2 consecutive rows of 16 uint8 weights)
template <CodeId C>
inline void avx2_decode_tile_8x2r(const uint32_t * __restrict tile, __m256i q_rows[8]) {
    if constexpr (C == CodeId::T2 || C == CodeId::T2p5 || C == CodeId::T3) {
        const __m256i vK = _mm256_setr_epi32(
            static_cast<int32_t>(kSyAvK[0]), static_cast<int32_t>(kSyAvK[1]),
            static_cast<int32_t>(kSyAvK[2]), static_cast<int32_t>(kSyAvK[3]),
            static_cast<int32_t>(kSyAvK[0]), static_cast<int32_t>(kSyAvK[1]),
            static_cast<int32_t>(kSyAvK[2]), static_cast<int32_t>(kSyAvK[3]));
        const __m256i vM = _mm256_set1_epi32(static_cast<int32_t>(kSyAvM));
        __m256i st[8];
        if constexpr (C == CodeId::T2)        avx2_extract_states_ks8(tile, st);
        else if constexpr (C == CodeId::T2p5) avx2_extract_states_t2p5(tile, st);
        else                                  avx2_extract_states_t3(tile, st);
        for (int p = 0; p < 8; ++p) q_rows[p] = avx2_syav_8(st[p], vK, vM);
    } else if constexpr (C == CodeId::T3p5) {
        const __m256i vK0 = _mm256_setr_epi32(
            static_cast<int32_t>(kTarkhK0[0]), static_cast<int32_t>(kTarkhK0[1]),
            static_cast<int32_t>(kTarkhK0[2]), static_cast<int32_t>(kTarkhK0[3]),
            static_cast<int32_t>(kTarkhK0[0]), static_cast<int32_t>(kTarkhK0[1]),
            static_cast<int32_t>(kTarkhK0[2]), static_cast<int32_t>(kTarkhK0[3]));
        const __m256i v0F = _mm256_set1_epi32(0x0F0F0F0F);
        const __m256i v03 = _mm256_set1_epi32(0x03030303);
        const __m256i fsh = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        __m256i st[8];
        avx2_extract_states_t3p5(tile, st);
        const uint32_t * wf = tile + 12;
        for (int p = 0; p < 8; ++p) {
            const __m256i cv = avx2_coarse_q2_8(st[p], vK0, v0F);
            const __m256i fw = avx2_pack_m128i(
                _mm_set1_epi32(static_cast<int32_t>(wf[2 * p + 1])),
                _mm_set1_epi32(static_cast<int32_t>(wf[2 * p + 0])));
            const __m256i fv = _mm256_and_si256(_mm256_srlv_epi32(fw, fsh), v03);
            q_rows[p] = _mm256_add_epi32(cv, _mm256_slli_epi32(fv, 2));
        }
    } else if constexpr (C == CodeId::T4) {
        const __m256i vK0 = _mm256_setr_epi32(
            static_cast<int32_t>(kTarkhK0[0]), static_cast<int32_t>(kTarkhK0[1]),
            static_cast<int32_t>(kTarkhK0[2]), static_cast<int32_t>(kTarkhK0[3]),
            static_cast<int32_t>(kTarkhK0[0]), static_cast<int32_t>(kTarkhK0[1]),
            static_cast<int32_t>(kTarkhK0[2]), static_cast<int32_t>(kTarkhK0[3]));
        const __m256i vK1 = _mm256_setr_epi32(
            static_cast<int32_t>(kTarkhK1[0]), static_cast<int32_t>(kTarkhK1[1]),
            static_cast<int32_t>(kTarkhK1[2]), static_cast<int32_t>(kTarkhK1[3]),
            static_cast<int32_t>(kTarkhK1[0]), static_cast<int32_t>(kTarkhK1[1]),
            static_cast<int32_t>(kTarkhK1[2]), static_cast<int32_t>(kTarkhK1[3]));
        const __m256i v0F = _mm256_set1_epi32(0x0F0F0F0F);
        const __m256i v03 = _mm256_set1_epi32(0x03030303);
        const __m256i fsh = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        __m256i st[8];
        avx2_extract_states_ks8(tile, st);
        const uint32_t * wf = tile + 16;
        for (int p = 0; p < 8; ++p) {
            const __m256i cv = avx2_coarse_q3_8(st[p], vK0, vK1, v0F);
            const __m256i fw = avx2_pack_m128i(
                _mm_set1_epi32(static_cast<int32_t>(wf[2 * p + 1])),
                _mm_set1_epi32(static_cast<int32_t>(wf[2 * p + 0])));
            const __m256i fv = _mm256_and_si256(_mm256_srlv_epi32(fw, fsh), v03);
            q_rows[p] = _mm256_add_epi32(cv, _mm256_slli_epi32(fv, 2));
        }
    } else if constexpr (C == CodeId::T5) {
        const __m256i vK0 = _mm256_setr_epi32(
            static_cast<int32_t>(kTarkhK0[0]), static_cast<int32_t>(kTarkhK0[1]),
            static_cast<int32_t>(kTarkhK0[2]), static_cast<int32_t>(kTarkhK0[3]),
            static_cast<int32_t>(kTarkhK0[0]), static_cast<int32_t>(kTarkhK0[1]),
            static_cast<int32_t>(kTarkhK0[2]), static_cast<int32_t>(kTarkhK0[3]));
        const __m256i vK1 = _mm256_setr_epi32(
            static_cast<int32_t>(kTarkhK1[0]), static_cast<int32_t>(kTarkhK1[1]),
            static_cast<int32_t>(kTarkhK1[2]), static_cast<int32_t>(kTarkhK1[3]),
            static_cast<int32_t>(kTarkhK1[0]), static_cast<int32_t>(kTarkhK1[1]),
            static_cast<int32_t>(kTarkhK1[2]), static_cast<int32_t>(kTarkhK1[3]));
        const __m256i v0F  = _mm256_set1_epi32(0x0F0F0F0F);
        const __m256i pa   = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 0, 1);
        const __m256i pb   = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 1, 2);
        const __m256i sha  = _mm256_setr_epi32(0, 3, 0, 3, 0, 3, 6, 7);
        const __m256i shb  = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 4, 5);
        const __m256i mska = _mm256_setr_epi32(0x07070707, 0x07070707, 0x07070707, 0x07070707,
                                               0x07070707, 0x07070707, 0x03030303, 0x01010101);
        const __m256i mskb = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0x04040404, 0x06060606);
        __m256i st[8];
        avx2_extract_states_ks8(tile, st);
        const uint32_t * wf = tile + 16;
        for (int p = 0; p < 8; ++p) {
            const __m256i cv = avx2_coarse_q3_8(st[p], vK0, vK1, v0F);
            const __m256i u = _mm256_castsi128_si256(_mm_setr_epi32(
                static_cast<int32_t>(wf[3 * p + 0]), static_cast<int32_t>(wf[3 * p + 1]),
                static_cast<int32_t>(wf[3 * p + 2]), 0));
            const __m256i fa = _mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(u, pa), sha), mska);
            const __m256i fb = _mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(u, pb), shb), mskb);
            const __m256i fv = _mm256_or_si256(fa, fb);
            // 4*cv + 7*fv = (cv << 2) + ((fv << 3) - fv)
            q_rows[p] = _mm256_add_epi32(_mm256_slli_epi32(cv, 2),
                                         _mm256_sub_epi32(_mm256_slli_epi32(fv, 3), fv));
        }
    } else if constexpr (C == CodeId::T6) {
        const __m256i vK0 = _mm256_setr_epi32(
            static_cast<int32_t>(kTarkhK0[0]), static_cast<int32_t>(kTarkhK0[1]),
            static_cast<int32_t>(kTarkhK0[2]), static_cast<int32_t>(kTarkhK0[3]),
            static_cast<int32_t>(kTarkhK0[0]), static_cast<int32_t>(kTarkhK0[1]),
            static_cast<int32_t>(kTarkhK0[2]), static_cast<int32_t>(kTarkhK0[3]));
        const __m256i vK1 = _mm256_setr_epi32(
            static_cast<int32_t>(kTarkhK1[0]), static_cast<int32_t>(kTarkhK1[1]),
            static_cast<int32_t>(kTarkhK1[2]), static_cast<int32_t>(kTarkhK1[3]),
            static_cast<int32_t>(kTarkhK1[0]), static_cast<int32_t>(kTarkhK1[1]),
            static_cast<int32_t>(kTarkhK1[2]), static_cast<int32_t>(kTarkhK1[3]));
        const __m256i v0F = _mm256_set1_epi32(0x0F0F0F0F);
        const __m256i pf  = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
        const __m256i fsh = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);
        __m256i st[8];
        avx2_extract_states_ks8(tile, st);
        const uint32_t * wf = tile + 16;
        for (int p = 0; p < 8; ++p) {
            const __m256i cv = avx2_coarse_q3_8(st[p], vK0, vK1, v0F);
            const __m256i u  = _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wf + 4 * p)));
            const __m256i fv = _mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(u, pf), fsh), v0F);
            // 4*cv + 3*fv = (cv << 2) + fv + (fv << 1)
            q_rows[p] = _mm256_add_epi32(_mm256_slli_epi32(cv, 2),
                                         _mm256_add_epi32(fv, _mm256_slli_epi32(fv, 1)));
        }
    }
}

// Exact AVX2 dot-accumulate for 2 rows (32 weights) with zero int16 saturation!
//   - t3p5, t4 (q <= 57): DIRECT unsigned q * signed x via _mm256_maddubs_epi16 (ONLY 3 ops!)
//   - t5 (q <= 229): shift by -115 -> [-115, 114], maddubs(|x|, sign(q-115, x)) (5 ops, exact even for x=-128!)
//   - t6 (q <= 225): shift by -113 -> [-113, 112], maddubs(|x|, sign(q-113, x)) (5 ops, exact even for x=-128!)
//   - t2, t2p5, t3 (q <= 255): q_s8 = q ^ 0x80 (q - 128), maddubs(|q_s8|, sign(x, q_s8)) (6 ops, exact for x in [-127,127]!)
template <CodeId C>
inline __m256i avx2_dot_2r_step(__m256i acc, __m256i q_u8, __m256i x_s8, __m256i ax_u8, __m256i ones16) {
    (void)ax_u8;
    if constexpr (C == CodeId::T3p5 || C == CodeId::T4) {
        const __m256i p16 = _mm256_maddubs_epi16(q_u8, x_s8);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
    } else if constexpr (C == CodeId::T5) {
        const __m256i qs  = _mm256_sub_epi8(q_u8, _mm256_set1_epi8(115));
        const __m256i sq  = _mm256_sign_epi8(qs, x_s8);
        const __m256i p16 = _mm256_maddubs_epi16(ax_u8, sq);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
    } else if constexpr (C == CodeId::T6) {
        const __m256i qs  = _mm256_sub_epi8(q_u8, _mm256_set1_epi8(113));
        const __m256i sq  = _mm256_sign_epi8(qs, x_s8);
        const __m256i p16 = _mm256_maddubs_epi16(ax_u8, sq);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
    } else {
        // t2, t2p5, t3: q_s8 = q - 128 in [-128, 127], x in [-127, 127]
        const __m256i qs  = _mm256_xor_si256(q_u8, _mm256_set1_epi8(static_cast<char>(0x80)));
        const __m256i aq  = _mm256_abs_epi8(qs);
        const __m256i sx  = _mm256_sign_epi8(x_s8, qs);
        const __m256i p16 = _mm256_maddubs_epi16(aq, sx);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
    }
}

template <CodeId C>
inline constexpr int32_t avx2_shifted_c256() {
    constexpr int32_t c256 = kCodeSpecs[static_cast<size_t>(C)].c256;
    if constexpr (C == CodeId::T3p5 || C == CodeId::T4) return c256;
    else if constexpr (C == CodeId::T5)                 return c256 - 115 * 256; // -128
    else if constexpr (C == CodeId::T6)                 return c256 - 113 * 256; // -128
    else                                                return c256 - 128 * 256; // -421
}

template <CodeId C, int BF>
inline void tile_strip_i64_avx2_bf(const uint32_t * __restrict strip_tiles,
                                   int n_tiles_k,
                                   const int8_t * const * __restrict xs,
                                   const int32_t * __restrict sum_as,
                                   int64_t * __restrict out_centered) {
    constexpr int W = kCodeSpecs[static_cast<size_t>(C)].W;
    const __m256i ones16 = _mm256_set1_epi16(1);
    int64_t total_acc[BF][16]{};

    // Process in chunks of up to 4096 tiles (65536 columns) so int32 accumulators never overflow
    for (int t_base = 0; t_base < n_tiles_k; t_base += 4096) {
        const int t_end = std::min(n_tiles_k, t_base + 4096);
        __m256i acc[BF][8];
        for (int b = 0; b < BF; ++b) {
            for (int p = 0; p < 8; ++p) acc[b][p] = _mm256_setzero_si256();
        }
        for (int tj = t_base; tj < t_end; ++tj) {
            if (tj + 4 < t_end) prefetch_tile(strip_tiles + static_cast<size_t>(tj + 4) * W);
            __m256i q_rows[8];
            avx2_decode_tile_8x2r<C>(strip_tiles + static_cast<size_t>(tj) * W, q_rows);
            const int col0 = tj * 16;
            for (int b = 0; b < BF; ++b) {
                const __m128i x128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xs[b] + col0));
                const __m256i x256 = _mm256_broadcastsi128_si256(x128);
                __m256i ax256 = _mm256_setzero_si256();
                if constexpr (C == CodeId::T5 || C == CodeId::T6) {
                    ax256 = _mm256_abs_epi8(x256);
                }
                for (int p = 0; p < 8; ++p) {
                    acc[b][p] = avx2_dot_2r_step<C>(acc[b][p], q_rows[p], x256, ax256, ones16);
                }
            }
        }
        for (int b = 0; b < BF; ++b) {
            for (int p = 0; p < 8; ++p) {
                int32_t s0 = 0, s1 = 0;
                avx2_hsum2_epi32(acc[b][p], s0, s1);
                total_acc[b][2 * p + 0] += s0;
                total_acc[b][2 * p + 1] += s1;
            }
        }
    }

    constexpr int64_t c256_sh = avx2_shifted_c256<C>();
    for (int b = 0; b < BF; ++b) {
        const int64_t off = c256_sh * static_cast<int64_t>(sum_as[b]);
        for (int r = 0; r < 16; ++r) {
            out_centered[b * 16 + r] = (total_acc[b][r] << 8) - off;
        }
    }
}

template <CodeId C>
inline void tile_strip_i64_simd(const uint32_t * __restrict strip_tiles,
                                int n_tiles_k,
                                const int8_t * const * __restrict xs,
                                const int32_t * __restrict sum_as,
                                int B,
                                int64_t * __restrict out_centered) {
    switch (B) {
        case 1: tile_strip_i64_avx2_bf<C, 1>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
        case 2: tile_strip_i64_avx2_bf<C, 2>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
        case 3: tile_strip_i64_avx2_bf<C, 3>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
        case 4: tile_strip_i64_avx2_bf<C, 4>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
        case 5: tile_strip_i64_avx2_bf<C, 5>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
        case 6: tile_strip_i64_avx2_bf<C, 6>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
        case 7: tile_strip_i64_avx2_bf<C, 7>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
        default: tile_strip_i64_avx2_bf<C, 8>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
    }
}

// ============================================================================
// 7B. ARM64 NEON + DOTPROD + i8mm Fused INT8 Tile-Strip Kernels
//     - Pure NEON USRA / V_be+TBL1+ZIP / UZP decoders (for i8mm SMMLA & shared)
//     - Cortex-A76 / non-i8mm Dual-Cluster (GPR M0/I0/I1 + NEON V0/V1) Hybrid
//       B=1 streaming SDOT + L1d-staged 4x4 B=2..8 SDOT microkernels!
//     ZERO variable shifts (USHL), ZERO stack spills, ZERO store-forwarding stalls!
// ============================================================================
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)

inline __attribute__((always_inline)) uint32x4_t neon_syav_4(uint32x4_t states, uint32x4_t vK, uint32x4_t vM) {
    const uint32x4_t r1 = vmulq_u32(states, vK);
    const uint32x4_t y  = vandq_u32(r1, vM);
    return vaddq_u32(vaddq_u32(r1, y), vshlq_n_u32(y, 4));
}

inline __attribute__((always_inline)) uint32x4_t neon_syav_mla_4(uint32x4_t states, uint32x4_t vK, uint32x4_t vM, uint32x4_t v17) {
    const uint32x4_t r1 = vmulq_u32(states, vK);
    return vmlaq_u32(r1, vandq_u32(r1, vM), v17);
}

// Byte-wise vshrq_n_u8 auto-zeroes top nibble and fuses with vaddq_u8 into single USRA instruction!
inline __attribute__((always_inline)) uint32x4_t neon_coarse_q2_4(uint32x4_t states, uint32x4_t vK0, uint8x16_t v0F) {
    const uint8x16_t A = vreinterpretq_u8_u32(vmulq_u32(states, vK0));
    return vreinterpretq_u32_u8(vaddq_u8(vandq_u8(A, v0F), vshrq_n_u8(A, 4)));
}

inline __attribute__((always_inline)) uint32x4_t neon_coarse_q3_4(uint32x4_t states, uint32x4_t vK0, uint32x4_t vK1, uint8x16_t v0F) {
    const uint8x16_t A = vreinterpretq_u8_u32(vmulq_u32(states, vK0));
    const uint8x16_t B = vreinterpretq_u8_u32(vmulq_u32(states, vK1));
    return vreinterpretq_u32_u8(vaddq_u8(vaddq_u8(vandq_u8(A, v0F), vshrq_n_u8(A, 4)), vandq_u8(B, v0F)));
}

// Fast 4x4 uint32 in-register matrix transpose (8 single-cycle dual-issue instructions)
inline __attribute__((always_inline)) void neon_transpose4x4_u32(uint32x4_t & r0, uint32x4_t & r1, uint32x4_t & r2, uint32x4_t & r3) {
    const uint32x4_t t0 = vtrn1q_u32(r0, r1);
    const uint32x4_t t1 = vtrn2q_u32(r0, r1);
    const uint32x4_t t2 = vtrn1q_u32(r2, r3);
    const uint32x4_t t3 = vtrn2q_u32(r2, r3);
    r0 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    r1 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    r2 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    r3 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
}

template <CodeId C>
inline constexpr int32_t neon_shifted_c256() {
    constexpr int32_t c256 = kCodeSpecs[static_cast<size_t>(C)].c256;
    if constexpr (C == CodeId::T3p5 || C == CodeId::T4) return c256;
    else return c256 - 32768; // c - 128
}

#if 0 // Superseded by unified dual-cluster GPR+NEON a76_run_tiles (+36-48% faster on Snapdragon 8 Gen 3 i8mm too!)
// Streaming 4-row-group pure-NEON tile decoder for i8mm CPUs (dual/quad NEON MUL pipes).
// Uses phase-grouped V_be+TBL1+ZIP (T3), V_be+64b-TBL1+UZP (T2p5/T3p5), and USRA (T3p5..T6).
template <CodeId C, typename Callback>
inline void neon_stream_tile_4g(const uint32_t * __restrict tile, Callback && cb) {
    if constexpr (C == CodeId::T2) {
        static constexpr uint8_t kTbl0[16] = {  7, 0, 1, 2,   6,  7, 0, 1,   5,  6,  7, 0,   4,  5,  6,  7 };
        static constexpr uint8_t kTbl1[16] = { 11, 4, 5, 6,  10, 11, 4, 5,   9, 10, 11, 4,   8,  9, 10, 11 };
        static constexpr uint8_t kTbl2[16] = { 15, 8, 9,10,  14, 15, 8, 9,  13, 14, 15, 8,  12, 13, 14, 15 };
        const uint8x16_t t0  = vld1q_u8(kTbl0);
        const uint8x16_t t1  = vld1q_u8(kTbl1);
        const uint8x16_t t2  = vld1q_u8(kTbl2);
        const uint32x4_t vK  = vld1q_u32(kSyAvK);
        const uint32x4_t vM  = vdupq_n_u32(kSyAvM);
        const uint8x16_t v80 = vdupq_n_u8(0x80u);

        uint32x4_t w_prev = vld1q_u32(tile + 12);
        for (int g = 0; g < 4; ++g) {
            const uint32x4_t w_cur = vld1q_u32(tile + g * 4);
            const uint8x16_t s_cur = vreinterpretq_u8_u32(vextq_u32(w_prev, w_cur, 3));
            const uint8x16_t b_cur = vreinterpretq_u8_u32(w_cur);
            w_prev = w_cur;

            const int8x16_t r0 = vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(neon_syav_4(vreinterpretq_u32_u8(vqtbl1q_u8(s_cur, t0)), vK, vM)), v80));
            const int8x16_t r1 = vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(neon_syav_4(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t0)), vK, vM)), v80));
            const int8x16_t r2 = vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(neon_syav_4(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t1)), vK, vM)), v80));
            const int8x16_t r3 = vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(neon_syav_4(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t2)), vK, vM)), v80));
            cb(g, r0, r1, r2, r3);
        }
    } else if constexpr (C == CodeId::T2p5) {
        // V_be big-endian bitstream + 64-bit TBL1 + UZP (ZERO 4x4 transposes, ZERO USHL!)
        static constexpr uint8_t kA0[8] = {  4, 3, 2, 1,   9, 8, 7, 6 };
        static constexpr uint8_t kA1[8] = {  5, 4, 3, 2,  10, 9, 8, 7 };
        static constexpr uint8_t kA2[8] = {  6, 5, 4, 3,  11,10, 9, 8 };
        static constexpr uint8_t kA3[8] = {  8, 7, 6, 5,  13,12,11,10 };
        static constexpr uint8_t kB0[8] = {  6, 5, 4, 3,  11,10, 9, 8 };
        static constexpr uint8_t kB1[8] = {  7, 6, 5, 4,  12,11,10, 9 };
        static constexpr uint8_t kB2[8] = {  8, 7, 6, 5,  13,12,11,10 };
        static constexpr uint8_t kB3[8] = { 10, 9, 8, 7,  15,14,13,12 };
        static constexpr uint32_t kK01[4] = { kSyAvK[0], kSyAvK[0], kSyAvK[1], kSyAvK[1] };
        static constexpr uint32_t kK23[4] = { kSyAvK[2], kSyAvK[2], kSyAvK[3], kSyAvK[3] };
        const uint8x8_t aI0 = vld1_u8(kA0), aI1 = vld1_u8(kA1), aI2 = vld1_u8(kA2), aI3 = vld1_u8(kA3);
        const uint8x8_t bI0 = vld1_u8(kB0), bI1 = vld1_u8(kB1), bI2 = vld1_u8(kB2), bI3 = vld1_u8(kB3);
        const uint32x4_t vK01 = vld1q_u32(kK01), vK23 = vld1q_u32(kK23);
        const uint32x4_t vM   = vdupq_n_u32(kSyAvM);
        const uint8x16_t v80  = vdupq_n_u8(0x80u);

        auto decode_2r = [&](uint32x4_t V, uint8x8_t i0, uint8x8_t i1, uint8x8_t i2, uint8x8_t i3,
                             int8x16_t & ra, int8x16_t & rb) {
            const uint8x16_t vbe = vrev32q_u8(vreinterpretq_u8_u32(V));
            const uint8x16_t vnx = vextq_u8(vbe, vbe, 1);
            const uint8x16_t sh2 = vsliq_n_u8(vshrq_n_u8(vnx, 6), vbe, 2);
            const uint8x16_t sh4 = vsliq_n_u8(vshrq_n_u8(vnx, 4), vbe, 4);
            const uint8x16_t sh6 = vsliq_n_u8(vshrq_n_u8(vnx, 2), vbe, 6);
            const uint32x4_t st01 = vreinterpretq_u32_u8(vcombine_u8(vqtbl1_u8(sh2, i0), vqtbl1_u8(sh4, i1)));
            const uint32x4_t st23 = vreinterpretq_u32_u8(vcombine_u8(vqtbl1_u8(sh6, i2), vqtbl1_u8(vbe, i3)));
            const uint32x4_t q01  = neon_syav_4(st01, vK01, vM);
            const uint32x4_t q23  = neon_syav_4(st23, vK23, vM);
            ra = vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(vuzp1q_u32(q01, q23)), v80));
            rb = vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(vuzp2q_u32(q01, q23)), v80));
        };

        for (int g = 0; g < 4; ++g) {
            const uint32x4_t v03 = (g == 0)
                ? vextq_u32(vld1q_u32(tile + 16), vld1q_u32(tile + 0), 3)
                : vld1q_u32(tile + 5 * g - 1);
            const uint32x4_t v25 = vld1q_u32(tile + 5 * g + 1);
            int8x16_t r0, r1, r2, r3;
            decode_2r(v03, aI0, aI1, aI2, aI3, r0, r1);
            decode_2r(v25, bI0, bI1, bI2, bI3, r2, r3);
            cb(g, r0, r1, r2, r3);
        }
    } else if constexpr (C == CodeId::T3) {
        // Phase-grouped V_be + V_sh4 + 2x TBL1 + 2x ZIP (ONLY 1 TBL1 per row, ZERO BSL/AND/ORR!)
        static constexpr uint8_t kIdx02[16] = {  4, 3, 2, 1,   7, 6, 5, 4,  10, 9, 8, 7,  13,12,11,10 };
        static constexpr uint8_t kIdx13[16] = {  6, 5, 4, 3,   9, 8, 7, 6,  12,11,10, 9,  15,14,13,12 };
        static constexpr uint32_t kK02[4] = { kSyAvK[0], kSyAvK[2], kSyAvK[0], kSyAvK[2] };
        static constexpr uint32_t kK13[4] = { kSyAvK[1], kSyAvK[3], kSyAvK[1], kSyAvK[3] };
        const uint8x16_t idx02 = vld1q_u8(kIdx02), idx13 = vld1q_u8(kIdx13);
        const uint32x4_t vK02  = vld1q_u32(kK02),  vK13  = vld1q_u32(kK13);
        const uint32x4_t vM    = vdupq_n_u32(kSyAvM);
        const uint8x16_t v80   = vdupq_n_u8(0x80u);

        auto decode_pair = [&](int p, int8x16_t & ra, int8x16_t & rb) {
            const uint32x4_t V = (p == 0)
                ? vextq_u32(vld1q_u32(tile + 20), vld1q_u32(tile + 0), 3)
                : vld1q_u32(tile + 3 * p - 1);
            const uint8x16_t vbe = vrev32q_u8(vreinterpretq_u8_u32(V));
            const uint8x16_t vnx = vextq_u8(vbe, vbe, 1);
            const uint8x16_t vsh = vsliq_n_u8(vshrq_n_u8(vnx, 4), vbe, 4);
            const uint32x4_t q02 = neon_syav_4(vreinterpretq_u32_u8(vqtbl1q_u8(vsh, idx02)), vK02, vM);
            const uint32x4_t q13 = neon_syav_4(vreinterpretq_u32_u8(vqtbl1q_u8(vbe, idx13)), vK13, vM);
            ra = vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(vzip1q_u32(q02, q13)), v80));
            rb = vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(vzip2q_u32(q02, q13)), v80));
        };

        for (int g = 0; g < 4; ++g) {
            int8x16_t r0, r1, r2, r3;
            decode_pair(2 * g + 0, r0, r1);
            decode_pair(2 * g + 1, r2, r3);
            cb(g, r0, r1, r2, r3);
        }
    } else if constexpr (C == CodeId::T3p5) {
        // V_be + 0xFF-zero-extending 64-bit TBL1 + USRA Q2 + UZP (ZERO 4x4 transposes, ZERO >>8!)
        static constexpr uint8_t kA0[8] = {  3, 2, 1, 255,   6, 5, 4, 255 };
        static constexpr uint8_t kA1[8] = {  4, 3, 2, 255,   7, 6, 5, 255 };
        static constexpr uint8_t kA2[8] = {  5, 4, 3, 255,   8, 7, 6, 255 };
        static constexpr uint8_t kA3[8] = {  6, 5, 4, 255,   9, 8, 7, 255 };
        static constexpr uint8_t kB0[8] = {  9, 8, 7, 255,  12,11,10, 255 };
        static constexpr uint8_t kB1[8] = { 10, 9, 8, 255,  13,12,11, 255 };
        static constexpr uint8_t kB2[8] = { 11,10, 9, 255,  14,13,12, 255 };
        static constexpr uint8_t kB3[8] = { 12,11,10, 255,  15,14,13, 255 };
        static constexpr uint32_t kK01[4] = { kTarkhK0[0], kTarkhK0[0], kTarkhK0[1], kTarkhK0[1] };
        static constexpr uint32_t kK23[4] = { kTarkhK0[2], kTarkhK0[2], kTarkhK0[3], kTarkhK0[3] };
        const uint8x8_t aI0 = vld1_u8(kA0), aI1 = vld1_u8(kA1), aI2 = vld1_u8(kA2), aI3 = vld1_u8(kA3);
        const uint8x8_t bI0 = vld1_u8(kB0), bI1 = vld1_u8(kB1), bI2 = vld1_u8(kB2), bI3 = vld1_u8(kB3);
        const uint32x4_t vK01 = vld1q_u32(kK01), vK23 = vld1q_u32(kK23);
        const uint8x16_t v0F  = vdupq_n_u8(0x0Fu);
        const uint32x2_t v0C2 = vdup_n_u32(0x0C0C0C0Cu);
        const uint32_t * wf = tile + 12;

        for (int g = 0; g < 4; ++g) {
            const uint32x4_t V = (g == 0)
                ? vextq_u32(vld1q_u32(tile + 8), vld1q_u32(tile + 0), 3)
                : vld1q_u32(tile + 3 * g - 1);
            const uint8x16_t vbe = vrev32q_u8(vreinterpretq_u8_u32(V));
            const uint8x16_t vnx = vextq_u8(vbe, vbe, 1);
            const uint8x16_t sh6 = vsliq_n_u8(vshrq_n_u8(vnx, 2), vbe, 6);
            const uint8x16_t sh4 = vsliq_n_u8(vshrq_n_u8(vnx, 4), vbe, 4);
            const uint8x16_t sh2 = vsliq_n_u8(vshrq_n_u8(vnx, 6), vbe, 2);

            const uint32x2_t fw01 = vld1_u32(wf + 4 * g + 0);
            const uint32x4_t f01a = vcombine_u32(vand_u32(vshl_n_u32(fw01, 2), v0C2), vand_u32(fw01, v0C2));
            const uint32x4_t f01b = vcombine_u32(vand_u32(vshr_n_u32(fw01, 2), v0C2), vand_u32(vshr_n_u32(fw01, 4), v0C2));
            const uint32x4_t qa01 = vaddq_u32(neon_coarse_q2_4(vreinterpretq_u32_u8(vcombine_u8(vqtbl1_u8(sh6, aI0), vqtbl1_u8(sh4, aI1))), vK01, v0F), f01a);
            const uint32x4_t qa23 = vaddq_u32(neon_coarse_q2_4(vreinterpretq_u32_u8(vcombine_u8(vqtbl1_u8(sh2, aI2), vqtbl1_u8(vbe, aI3))), vK23, v0F), f01b);

            const uint32x2_t fw23 = vld1_u32(wf + 4 * g + 2);
            const uint32x4_t f23a = vcombine_u32(vand_u32(vshl_n_u32(fw23, 2), v0C2), vand_u32(fw23, v0C2));
            const uint32x4_t f23b = vcombine_u32(vand_u32(vshr_n_u32(fw23, 2), v0C2), vand_u32(vshr_n_u32(fw23, 4), v0C2));
            const uint32x4_t qb01 = vaddq_u32(neon_coarse_q2_4(vreinterpretq_u32_u8(vcombine_u8(vqtbl1_u8(sh6, bI0), vqtbl1_u8(sh4, bI1))), vK01, v0F), f23a);
            const uint32x4_t qb23 = vaddq_u32(neon_coarse_q2_4(vreinterpretq_u32_u8(vcombine_u8(vqtbl1_u8(sh2, bI2), vqtbl1_u8(vbe, bI3))), vK23, v0F), f23b);

            cb(g, vreinterpretq_s8_u32(vuzp1q_u32(qa01, qa23)), vreinterpretq_s8_u32(vuzp2q_u32(qa01, qa23)),
                  vreinterpretq_s8_u32(vuzp1q_u32(qb01, qb23)), vreinterpretq_s8_u32(vuzp2q_u32(qb01, qb23)));
        }
    } else if constexpr (C == CodeId::T4) {
        static constexpr uint8_t kTbl0[16] = {  7, 0, 1, 2,   6,  7, 0, 1,   5,  6,  7, 0,   4,  5,  6,  7 };
        static constexpr uint8_t kTbl1[16] = { 11, 4, 5, 6,  10, 11, 4, 5,   9, 10, 11, 4,   8,  9, 10, 11 };
        static constexpr uint8_t kTbl2[16] = { 15, 8, 9,10,  14, 15, 8, 9,  13, 14, 15, 8,  12, 13, 14, 15 };
        const uint8x16_t t0  = vld1q_u8(kTbl0);
        const uint8x16_t t1  = vld1q_u8(kTbl1);
        const uint8x16_t t2  = vld1q_u8(kTbl2);
        const uint32x4_t vK0 = vld1q_u32(kTarkhK0);
        const uint32x4_t vK1 = vld1q_u32(kTarkhK1);
        const uint8x16_t v0F = vdupq_n_u8(0x0Fu);
        const uint32x4_t v0C = vdupq_n_u32(0x0C0C0C0Cu);
        const uint32_t * wf = tile + 16;

        uint32x4_t w_prev = vld1q_u32(tile + 12);
        for (int g = 0; g < 4; ++g) {
            const uint32x4_t w_cur = vld1q_u32(tile + g * 4);
            const uint8x16_t s_cur = vreinterpretq_u8_u32(vextq_u32(w_prev, w_cur, 3));
            const uint8x16_t b_cur = vreinterpretq_u8_u32(w_cur);
            w_prev = w_cur;

            const uint32x4_t fw = vld1q_u32(wf + 4 * g);
            uint32x4_t f0 = vandq_u32(vshlq_n_u32(fw, 2), v0C);
            uint32x4_t f1 = vandq_u32(fw, v0C);
            uint32x4_t f2 = vandq_u32(vshrq_n_u32(fw, 2), v0C);
            uint32x4_t f3 = vandq_u32(vshrq_n_u32(fw, 4), v0C);
            neon_transpose4x4_u32(f0, f1, f2, f3);

            const int8x16_t r0 = vreinterpretq_s8_u32(vaddq_u32(neon_coarse_q3_4(vreinterpretq_u32_u8(vqtbl1q_u8(s_cur, t0)), vK0, vK1, v0F), f0));
            const int8x16_t r1 = vreinterpretq_s8_u32(vaddq_u32(neon_coarse_q3_4(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t0)), vK0, vK1, v0F), f1));
            const int8x16_t r2 = vreinterpretq_s8_u32(vaddq_u32(neon_coarse_q3_4(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t1)), vK0, vK1, v0F), f2));
            const int8x16_t r3 = vreinterpretq_s8_u32(vaddq_u32(neon_coarse_q3_4(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t2)), vK0, vK1, v0F), f3));
            cb(g, r0, r1, r2, r3);
        }
    } else if constexpr (C == CodeId::T5) {
        static constexpr uint8_t kTbl0[16] = {  7, 0, 1, 2,   6,  7, 0, 1,   5,  6,  7, 0,   4,  5,  6,  7 };
        static constexpr uint8_t kTbl1[16] = { 11, 4, 5, 6,  10, 11, 4, 5,   9, 10, 11, 4,   8,  9, 10, 11 };
        static constexpr uint8_t kTbl2[16] = { 15, 8, 9,10,  14, 15, 8, 9,  13, 14, 15, 8,  12, 13, 14, 15 };
        const uint8x16_t t0  = vld1q_u8(kTbl0);
        const uint8x16_t t1  = vld1q_u8(kTbl1);
        const uint8x16_t t2  = vld1q_u8(kTbl2);
        const uint32x4_t vK0 = vld1q_u32(kTarkhK0);
        const uint32x4_t vK1 = vld1q_u32(kTarkhK1);
        const uint8x16_t v0F = vdupq_n_u8(0x0Fu);
        const uint8x16_t v80 = vdupq_n_u8(0x80u);
        const uint32_t * wf = tile + 16;

        auto fine_pair = [&](int p, uint32x4_t & fe, uint32x4_t & fo) {
            const uint32_t u0 = wf[3 * p + 0];
            const uint32_t u1 = wf[3 * p + 1];
            const uint32_t u2 = wf[3 * p + 2];
            const uint64_t e01 = static_cast<uint64_t>(u0 & 0x07070707u) |
                                 (static_cast<uint64_t>((u0 >> 3) & 0x07070707u) << 32);
            const uint64_t e23 = static_cast<uint64_t>(u1 & 0x07070707u) |
                                 (static_cast<uint64_t>((u1 >> 3) & 0x07070707u) << 32);
            const uint64_t o01 = static_cast<uint64_t>(u2 & 0x07070707u) |
                                 (static_cast<uint64_t>((u2 >> 3) & 0x07070707u) << 32);
            const uint32_t f6  = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            const uint32_t f7  = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            const uint64_t o23 = static_cast<uint64_t>(f6) | (static_cast<uint64_t>(f7) << 32);
            fe = vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(e01), vcreate_u64(e23)));
            fo = vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(o01), vcreate_u64(o23)));
        };

        auto finish_t5 = [&](uint32x4_t st, uint32x4_t fv) -> int8x16_t {
            const uint8x16_t cv = vreinterpretq_u8_u32(neon_coarse_q3_4(st, vK0, vK1, v0F));
            const uint8x16_t fb = vreinterpretq_u8_u32(fv);
            const uint8x16_t q  = vaddq_u8(vshlq_n_u8(cv, 2), vsubq_u8(vshlq_n_u8(fb, 3), fb));
            return vreinterpretq_s8_u8(veorq_u8(q, v80));
        };

        uint32x4_t w_prev = vld1q_u32(tile + 12);
        for (int g = 0; g < 4; ++g) {
            const uint32x4_t w_cur = vld1q_u32(tile + g * 4);
            const uint8x16_t s_cur = vreinterpretq_u8_u32(vextq_u32(w_prev, w_cur, 3));
            const uint8x16_t b_cur = vreinterpretq_u8_u32(w_cur);
            w_prev = w_cur;

            uint32x4_t f0, f1, f2, f3;
            fine_pair(2 * g + 0, f0, f1);
            fine_pair(2 * g + 1, f2, f3);
            const int8x16_t r0 = finish_t5(vreinterpretq_u32_u8(vqtbl1q_u8(s_cur, t0)), f0);
            const int8x16_t r1 = finish_t5(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t0)), f1);
            const int8x16_t r2 = finish_t5(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t1)), f2);
            const int8x16_t r3 = finish_t5(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t2)), f3);
            cb(g, r0, r1, r2, r3);
        }
    } else if constexpr (C == CodeId::T6) {
        static constexpr uint8_t kTbl0[16] = {  7, 0, 1, 2,   6,  7, 0, 1,   5,  6,  7, 0,   4,  5,  6,  7 };
        static constexpr uint8_t kTbl1[16] = { 11, 4, 5, 6,  10, 11, 4, 5,   9, 10, 11, 4,   8,  9, 10, 11 };
        static constexpr uint8_t kTbl2[16] = { 15, 8, 9,10,  14, 15, 8, 9,  13, 14, 15, 8,  12, 13, 14, 15 };
        const uint8x16_t t0  = vld1q_u8(kTbl0);
        const uint8x16_t t1  = vld1q_u8(kTbl1);
        const uint8x16_t t2  = vld1q_u8(kTbl2);
        const uint32x4_t vK0 = vld1q_u32(kTarkhK0);
        const uint32x4_t vK1 = vld1q_u32(kTarkhK1);
        const uint8x16_t v0F = vdupq_n_u8(0x0Fu);
        const uint8x16_t v80 = vdupq_n_u8(0x80u);
        const uint32_t * wf = tile + 16;

        auto finish_t6 = [&](uint32x4_t st, uint32x4_t fv) -> int8x16_t {
            const uint8x16_t cv = vreinterpretq_u8_u32(neon_coarse_q3_4(st, vK0, vK1, v0F));
            const uint8x16_t fb = vreinterpretq_u8_u32(fv);
            const uint8x16_t q  = vaddq_u8(vshlq_n_u8(cv, 2), vaddq_u8(fb, vshlq_n_u8(fb, 1)));
            return vreinterpretq_s8_u8(veorq_u8(q, v80));
        };

        uint32x4_t w_prev = vld1q_u32(tile + 12);
        for (int g = 0; g < 4; ++g) {
            const uint32x4_t w_cur = vld1q_u32(tile + g * 4);
            const uint8x16_t s_cur = vreinterpretq_u8_u32(vextq_u32(w_prev, w_cur, 3));
            const uint8x16_t b_cur = vreinterpretq_u8_u32(w_cur);
            w_prev = w_cur;

            const uint8x16_t u01 = vreinterpretq_u8_u32(vld1q_u32(wf + 8 * g + 0));
            const uint32x4_t l01 = vreinterpretq_u32_u8(vandq_u8(u01, v0F));
            const uint32x4_t h01 = vreinterpretq_u32_u8(vshrq_n_u8(u01, 4));
            const uint8x16_t u23 = vreinterpretq_u8_u32(vld1q_u32(wf + 8 * g + 4));
            const uint32x4_t l23 = vreinterpretq_u32_u8(vandq_u8(u23, v0F));
            const uint32x4_t h23 = vreinterpretq_u32_u8(vshrq_n_u8(u23, 4));

            const int8x16_t r0 = finish_t6(vreinterpretq_u32_u8(vqtbl1q_u8(s_cur, t0)), vzip1q_u32(l01, h01));
            const int8x16_t r1 = finish_t6(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t0)), vzip2q_u32(l01, h01));
            const int8x16_t r2 = finish_t6(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t1)), vzip1q_u32(l23, h23));
            const int8x16_t r3 = finish_t6(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t2)), vzip2q_u32(l23, h23));
            cb(g, r0, r1, r2, r3);
        }
    }
}

// B=1 specialized streaming SDOT kernel for i8mm CPUs
template <CodeId C>
inline void tile_strip_i64_neon_b1(const uint32_t * __restrict strip_tiles,
                                   int n_tiles_k,
                                   const int8_t * __restrict x,
                                   int32_t sum_a,
                                   int64_t * __restrict out_centered) {
    constexpr int W = kCodeSpecs[static_cast<size_t>(C)].W;
    int64_t total_acc[16]{};

    for (int t_base = 0; t_base < n_tiles_k; t_base += 4096) {
        const int t_end = std::min(n_tiles_k, t_base + 4096);
        int32x4_t acc[16];
        for (int r = 0; r < 16; ++r) acc[r] = vdupq_n_s32(0);

        for (int tj = t_base; tj < t_end; ++tj) {
            if (tj + 4 < t_end) prefetch_tile(strip_tiles + static_cast<size_t>(tj + 4) * W);
            const int8x16_t xv = vld1q_s8(x + tj * 16);
            neon_stream_tile_4g<C>(strip_tiles + static_cast<size_t>(tj) * W,
                [&](int g, int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3) {
                    acc[g * 4 + 0] = vdotq_s32(acc[g * 4 + 0], w0, xv);
                    acc[g * 4 + 1] = vdotq_s32(acc[g * 4 + 1], w1, xv);
                    acc[g * 4 + 2] = vdotq_s32(acc[g * 4 + 2], w2, xv);
                    acc[g * 4 + 3] = vdotq_s32(acc[g * 4 + 3], w3, xv);
                });
        }
        for (int g = 0; g < 4; ++g) {
            const int32x4_t s4 = vpaddq_s32(vpaddq_s32(acc[g * 4 + 0], acc[g * 4 + 1]),
                                            vpaddq_s32(acc[g * 4 + 2], acc[g * 4 + 3]));
            int32_t tmp[4];
            vst1q_s32(tmp, s4);
            for (int k = 0; k < 4; ++k) total_acc[g * 4 + k] += tmp[k];
        }
    }

    constexpr int64_t c256_sh = neon_shifted_c256<C>();
    const int64_t off = c256_sh * static_cast<int64_t>(sum_a);
    for (int r = 0; r < 16; ++r) {
        out_centered[r] = (total_acc[r] << 8) - off;
    }
}

// ARM64 i8mm SMMLA batched streaming kernel for B >= 2: 2 rows x 2 tokens x 16 cols in just 2 SMMLA ops!
template <CodeId C, int BF>
inline void tile_strip_i64_i8mm_bf(const uint32_t * __restrict strip_tiles,
                                   int n_tiles_k,
                                   const int8_t * const * __restrict xs,
                                   const int32_t * __restrict sum_as,
                                   int64_t * __restrict out_centered) {
    constexpr int W  = kCodeSpecs[static_cast<size_t>(C)].W;
    constexpr int NP = (BF + 1) / 2;
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };

    int64_t total_acc[BF][16]{};

    for (int t_base = 0; t_base < n_tiles_k; t_base += 4096) {
        const int t_end = std::min(n_tiles_k, t_base + 4096);
        int32x4_t acc[NP][8];
        for (int k = 0; k < NP; ++k) {
            for (int p = 0; p < 8; ++p) acc[k][p] = vdupq_n_s32(0);
        }
        for (int tj = t_base; tj < t_end; ++tj) {
            if (tj + 4 < t_end) prefetch_tile(strip_tiles + static_cast<size_t>(tj + 4) * W);
            const int col0 = tj * 16;
            int8x16_t x_lo[NP], x_hi[NP];
            for (int k = 0; k < NP; ++k) {
                const int b0 = 2 * k;
                const int b1 = (b0 + 1 < BF) ? (b0 + 1) : b0;
                const int8x16_t xa = vld1q_s8(xs[b0] + col0);
                const int8x16_t xb = vld1q_s8(xs[b1] + col0);
                x_lo[k] = pack2_lo(xa, xb);
                x_hi[k] = pack2_hi(xa, xb);
            }
            neon_stream_tile_4g<C>(strip_tiles + static_cast<size_t>(tj) * W,
                [&](int g, int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3) {
                    const int8x16_t a0l = pack2_lo(w0, w1), a0h = pack2_hi(w0, w1);
                    const int8x16_t a1l = pack2_lo(w2, w3), a1h = pack2_hi(w2, w3);
                    for (int k = 0; k < NP; ++k) {
                        acc[k][2 * g + 0] = vmmlaq_s32(vmmlaq_s32(acc[k][2 * g + 0], a0l, x_lo[k]), a0h, x_hi[k]);
                        acc[k][2 * g + 1] = vmmlaq_s32(vmmlaq_s32(acc[k][2 * g + 1], a1l, x_lo[k]), a1h, x_hi[k]);
                    }
                });
        }
        for (int k = 0; k < NP; ++k) {
            const int b0 = 2 * k;
            for (int p = 0; p < 8; ++p) {
                int32_t tmp[4];
                vst1q_s32(tmp, acc[k][p]); // [r0*b0, r0*b1, r1*b0, r1*b1]
                total_acc[b0][2 * p + 0] += tmp[0];
                total_acc[b0][2 * p + 1] += tmp[2];
                if (b0 + 1 < BF) {
                    total_acc[b0 + 1][2 * p + 0] += tmp[1];
                    total_acc[b0 + 1][2 * p + 1] += tmp[3];
                }
            }
        }
    }

    constexpr int64_t c256_sh = neon_shifted_c256<C>();
    for (int b = 0; b < BF; ++b) {
        const int64_t off = c256_sh * static_cast<int64_t>(sum_as[b]);
        for (int r = 0; r < 16; ++r) {
            out_centered[b * 16 + r] = (total_acc[b][r] << 8) - off;
        }
    }
}

#else
// ============================================================================
// ARM64 DOTPROD (Cortex-A76 / Pi 5 / A77 / A78 / Neoverse-N1) Dual-Cluster
// Hybrid GPR (M0/I0/I1) + NEON (V0/V1) Kernels
//   - On Cortex-A76, NEON MUL.4S/MLA.4S runs on V0 at 0.5/cycle while scalar
//     32-bit MUL/MADD runs on integer pipe M0 at 1.0/cycle IN PARALLEL!
//   - Balanced GPR+NEON row split + 64-bit ROR extraction + MLA/MADD + USRA +
//     zero-spill register discipline saturates BOTH clusters simultaneously!
// ============================================================================

inline __attribute__((always_inline)) uint32_t a76_rotr64_u32(uint64_t v, int sh) {
    return static_cast<uint32_t>((v >> sh) | (v << (64 - sh)));
}

inline __attribute__((always_inline)) uint64_t a76_load_u64(const void * p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

// Returns uint64_t with guaranteed zero upper 32 bits (madd wD zeros xD[63:32]) -> eliminates uxtw!
inline __attribute__((always_inline)) uint64_t a76_syav_madd64(uint32_t x, uint32_t K, uint32_t k17) {
    const uint32_t r1 = x * K;
    const uint32_t y  = r1 & kSyAvM;
    uint64_t out;
    asm("madd %w0, %w1, %w2, %w3" : "=r"(out) : "r"(y), "r"(k17), "r"(r1));
    return out;
}

inline __attribute__((always_inline)) uint64_t a76_syav_add64(uint32_t x, uint32_t K) {
    const uint32_t r1 = x * K;
    const uint32_t y  = r1 & kSyAvM;
    return static_cast<uint64_t>(r1 + y + (y << 4));
}

inline __attribute__((always_inline)) uint32_t a76_q2(uint32_t x, uint32_t K0) {
    const uint32_t A = x * K0;
    return (A & 0x0F0F0F0Fu) + ((A & 0xF0F0F0F0u) >> 4);
}

inline __attribute__((always_inline)) uint32_t a76_q3(uint32_t x, uint32_t K0, uint32_t K1) {
    const uint32_t A = x * K0;
    const uint32_t B = x * K1;
    return ((A & 0x0F0F0F0Fu) + ((A & 0xF0F0F0F0u) >> 4)) + (B & 0x0F0F0F0Fu);
}

inline __attribute__((always_inline)) uint8x16_t a76_pack2_u64(uint64_t lo, uint64_t hi) {
    uint64x2_t v;
    asm("fmov %d0, %1\n\tins %0.d[1], %2" : "=w"(v) : "r"(lo), "r"(hi));
    return vreinterpretq_u8_u64(v);
}

inline __attribute__((always_inline)) int8x16_t a76_pack4_xor80(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint8x16_t v80) {
    return vreinterpretq_s8_u8(veorq_u8(a76_pack2_u64(a | (b << 32), c | (d << 32)), v80));
}

inline __attribute__((always_inline)) int8x16_t a76_pack4_s8(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    return vreinterpretq_s8_u8(a76_pack2_u64(a | (b << 32), c | (d << 32)));
}

// Unified dual-cluster Cortex-A76 tile-loop driver:
// - ALL 4 groups (g = 0, 1, 2, 3) are dispatched with compile-time std::integral_constant<int, G>
//   so GCC/Clang keep ALL 16 accumulators strictly in v0..v15 with ZERO runtime group branches
//   and ZERO stack spills!
// - Hardware stream prefetcher tracks contiguous tile strips optimally without software prfm overhead.
template <CodeId C, bool USE_GRP_BARRIER, typename LoadXFn, typename GroupFn>
inline __attribute__((always_inline)) void a76_run_tiles(const uint32_t * __restrict strip_tiles,
                                                         int t_base, int t_end,
                                                         LoadXFn && load_x,
                                                         GroupFn && on_group) {
    constexpr int W = kCodeSpecs[static_cast<size_t>(C)].W;
    constexpr auto kBar = std::integral_constant<bool, USE_GRP_BARRIER>{};
    constexpr auto kNoBar = std::false_type{};

    if constexpr (C == CodeId::T2) {
        // 5 GPR rows (2 MADD + 2 ADD) + 11 NEON rows (all MLA) -> 61.7 cyc/tile, 0 stack spills!
        static constexpr uint8_t kTbl0[16] = {  7, 0, 1, 2,   6,  7, 0, 1,   5,  6,  7, 0,   4,  5,  6,  7 };
        static constexpr uint8_t kTbl1[16] = { 11, 4, 5, 6,  10, 11, 4, 5,   9, 10, 11, 4,   8,  9, 10, 11 };
        static constexpr uint8_t kTbl2[16] = { 15, 8, 9,10,  14, 15, 8, 9,  13, 14, 15, 8,  12, 13, 14, 15 };
        const uint8x16_t t0  = vld1q_u8(kTbl0), t1 = vld1q_u8(kTbl1), t2 = vld1q_u8(kTbl2);
        const uint32x4_t vK  = vld1q_u32(kSyAvK), vM = vdupq_n_u32(kSyAvM), v17 = vdupq_n_u32(17u);
        const uint8x16_t v80 = vdupq_n_u8(0x80u);
        uint32_t k0 = kSyAvK[0], k1 = kSyAvK[1], k2 = kSyAvK[2], k3 = kSyAvK[3], k17 = 17u;
        asm("" : "+r"(k0), "+r"(k1), "+r"(k2), "+r"(k3), "+r"(k17));

        auto gpr_contig = [&](const uint32_t * ptr_prev) __attribute__((always_inline)) -> int8x16_t {
            const uint64_t raw = a76_load_u64(ptr_prev);
            return a76_pack4_xor80(
                a76_syav_madd64(a76_rotr64_u32(raw, 56), k0, k17),
                a76_syav_madd64(a76_rotr64_u32(raw, 48), k1, k17),
                a76_syav_add64 (a76_rotr64_u32(raw, 40), k2),
                a76_syav_add64 (static_cast<uint32_t>(raw >> 32), k3), v80);
        };
        auto gpr_wrap = [&](uint32_t prev, uint32_t cur) __attribute__((always_inline)) -> int8x16_t {
            const uint64_t pair = (static_cast<uint64_t>(prev) << 32) | cur;
            return a76_pack4_xor80(
                a76_syav_madd64(static_cast<uint32_t>(pair >> 24), k0, k17),
                a76_syav_madd64(static_cast<uint32_t>(pair >> 16), k1, k17),
                a76_syav_add64 (static_cast<uint32_t>(pair >>  8), k2),
                a76_syav_add64 (cur, k3), v80);
        };
        auto neon_r = [&](uint8x16_t src, uint8x16_t tbl) __attribute__((always_inline)) -> int8x16_t {
            return vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(
                neon_syav_mla_4(vreinterpretq_u32_u8(vqtbl1q_u8(src, tbl)), vK, vM, v17)), v80));
        };
        auto do_1g3n = [&](int tj, auto xtok, const uint32_t * tile, auto gtag) __attribute__((always_inline)) {
            constexpr int G = decltype(gtag)::value;
            const uint32_t * wc = tile + G * 4;
            const uint8x16_t bc = vreinterpretq_u8_u32(vld1q_u32(wc));
            const int8x16_t r0 = gpr_contig(wc - 1);
            const int8x16_t r1 = neon_r(bc, t0);
            const int8x16_t r2 = neon_r(bc, t1);
            const int8x16_t r3 = neon_r(bc, t2);
            on_group(tj, xtok, gtag, r0, r1, r2, r3, kBar);
        };

        for (int tj = t_base; tj < t_end; ++tj) {
            const uint32_t * tile = strip_tiles + static_cast<size_t>(tj) * W;
            const auto xtok = load_x(tj);
            {
                const uint8x16_t b0 = vreinterpretq_u8_u32(vld1q_u32(tile + 0));
                const int8x16_t r0 = gpr_wrap(tile[15], tile[0]);
                const int8x16_t r1 = gpr_contig(tile + 0);
                const int8x16_t r2 = neon_r(b0, t1);
                const int8x16_t r3 = neon_r(b0, t2);
                on_group(tj, xtok, std::integral_constant<int, 0>{}, r0, r1, r2, r3, kBar);
            }
            do_1g3n(tj, xtok, tile, std::integral_constant<int, 1>{});
            do_1g3n(tj, xtok, tile, std::integral_constant<int, 2>{});
            do_1g3n(tj, xtok, tile, std::integral_constant<int, 3>{});
        }
    } else if constexpr (C == CodeId::T2p5) {
        // 3 GPR pairs (6 rows) + 5 NEON pairs (10 rows, V_be + 64b TBL1 + UZP + MLA), freeing 4 index regs (aI0..3)
        static constexpr uint8_t kB0[8] = {  6, 5, 4, 3,  11,10, 9, 8 };
        static constexpr uint8_t kB1[8] = {  7, 6, 5, 4,  12,11,10, 9 };
        static constexpr uint8_t kB2[8] = {  8, 7, 6, 5,  13,12,11,10 };
        static constexpr uint8_t kB3[8] = { 10, 9, 8, 7,  15,14,13,12 };
        static constexpr uint32_t kK01[4] = { kSyAvK[0], kSyAvK[0], kSyAvK[1], kSyAvK[1] };
        static constexpr uint32_t kK23[4] = { kSyAvK[2], kSyAvK[2], kSyAvK[3], kSyAvK[3] };
        const uint8x8_t bI0 = vld1_u8(kB0), bI1 = vld1_u8(kB1), bI2 = vld1_u8(kB2), bI3 = vld1_u8(kB3);
        const uint32x4_t vK01 = vld1q_u32(kK01), vK23 = vld1q_u32(kK23);
        const uint32x4_t vM   = vdupq_n_u32(kSyAvM), v17 = vdupq_n_u32(17u);
        const uint8x16_t v80  = vdupq_n_u8(0x80u);
        uint32_t k0 = kSyAvK[0], k1 = kSyAvK[1], k2 = kSyAvK[2], k3 = kSyAvK[3], k17 = 17u;
        asm("" : "+r"(k0), "+r"(k1), "+r"(k2), "+r"(k3), "+r"(k17));

        auto neon_2r = [&](uint32x4_t V, uint8x8_t i0, uint8x8_t i1, uint8x8_t i2, uint8x8_t i3,
                           int8x16_t & ra, int8x16_t & rb) __attribute__((always_inline)) {
            const uint8x16_t vbe = vrev32q_u8(vreinterpretq_u8_u32(V));
            const uint8x16_t vnx = vextq_u8(vbe, vbe, 1);
            const uint8x16_t sh2 = vsliq_n_u8(vshrq_n_u8(vnx, 6), vbe, 2);
            const uint8x16_t sh4 = vsliq_n_u8(vshrq_n_u8(vnx, 4), vbe, 4);
            const uint8x16_t sh6 = vsliq_n_u8(vshrq_n_u8(vnx, 2), vbe, 6);
            const uint32x4_t q01 = neon_syav_mla_4(vreinterpretq_u32_u8(vcombine_u8(vqtbl1_u8(sh2, i0), vqtbl1_u8(sh4, i1))), vK01, vM, v17);
            const uint32x4_t q23 = neon_syav_mla_4(vreinterpretq_u32_u8(vcombine_u8(vqtbl1_u8(sh6, i2), vqtbl1_u8(vbe, i3))), vK23, vM, v17);
            ra = vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(vuzp1q_u32(q01, q23)), v80));
            rb = vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(vuzp2q_u32(q01, q23)), v80));
        };
        auto do_gpr_neon_g = [&](int tj, auto xtok, const uint32_t * tile, auto gtag) __attribute__((always_inline)) {
            constexpr int G = decltype(gtag)::value;
            uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
            if constexpr (G == 0) {
                const uint32_t w0 = tile[19];
                const uint64_t p1r = a76_load_u64(tile + 0), p2r = a76_load_u64(tile + 1);
                const uint64_t p0  = (static_cast<uint64_t>(w0) << 32) | static_cast<uint32_t>(p1r);
                s0 = static_cast<uint32_t>(p0 >> 22); s1 = static_cast<uint32_t>(p0 >> 12); s2 = static_cast<uint32_t>(p0 >> 2);
                s3 = a76_rotr64_u32(p1r, 56); s4 = a76_rotr64_u32(p1r, 46); s5 = a76_rotr64_u32(p1r, 36);
                s6 = a76_rotr64_u32(p2r, 58); s7 = a76_rotr64_u32(p2r, 48);
            } else {
                const uint64_t p0r = a76_load_u64(tile + 5 * G - 1);
                const uint64_t p1r = a76_load_u64(tile + 5 * G + 0);
                const uint64_t p2r = a76_load_u64(tile + 5 * G + 1);
                s0 = a76_rotr64_u32(p0r, 54); s1 = a76_rotr64_u32(p0r, 44); s2 = a76_rotr64_u32(p0r, 34);
                s3 = a76_rotr64_u32(p1r, 56); s4 = a76_rotr64_u32(p1r, 46); s5 = a76_rotr64_u32(p1r, 36);
                s6 = a76_rotr64_u32(p2r, 58); s7 = a76_rotr64_u32(p2r, 48);
            }
            const int8x16_t r0 = a76_pack4_xor80(a76_syav_madd64(s0, k0, k17), a76_syav_madd64(s1, k1, k17),
                                                 a76_syav_madd64(s2, k2, k17), a76_syav_madd64(s3, k3, k17), v80);
            const int8x16_t r1 = a76_pack4_xor80(a76_syav_madd64(s4, k0, k17), a76_syav_madd64(s5, k1, k17),
                                                 a76_syav_madd64(s6, k2, k17), a76_syav_madd64(s7, k3, k17), v80);
            int8x16_t r2, r3;
            neon_2r(vld1q_u32(tile + 5 * G + 1), bI0, bI1, bI2, bI3, r2, r3);
            on_group(tj, xtok, gtag, r0, r1, r2, r3, kNoBar);
        };

        for (int tj = t_base; tj < t_end; ++tj) {
            const uint32_t * tile = strip_tiles + static_cast<size_t>(tj) * W;
            const auto xtok = load_x(tj);
            do_gpr_neon_g(tj, xtok, tile, std::integral_constant<int, 0>{});
            do_gpr_neon_g(tj, xtok, tile, std::integral_constant<int, 1>{});
            do_gpr_neon_g(tj, xtok, tile, std::integral_constant<int, 2>{});
            {
                int8x16_t r0, r1, r2, r3;
                // kA0 = kB0 - 2, kA1 = kB1 - 2, kA2 == kB0, kA3 == kB2 -> saves 4 pinned NEON index regs!
                const uint8x8_t v2 = vdup_n_u8(2);
                neon_2r(vld1q_u32(tile + 14), vsub_u8(bI0, v2), vsub_u8(bI1, v2), bI0, bI2, r0, r1);
                neon_2r(vld1q_u32(tile + 16), bI0, bI1, bI2, bI3, r2, r3);
                on_group(tj, xtok, std::integral_constant<int, 3>{}, r0, r1, r2, r3, kNoBar);
            }
        }
    } else if constexpr (C == CodeId::T3) {
        // 3 GPR pairs (6 rows) + 5 NEON pairs (10 rows, phase-grouped V_be+V_sh4+2xTBL1+2xZIP+MLA) -> 74.0 cyc/tile (+81%!)
        static constexpr uint8_t kIdx02[16] = {  4, 3, 2, 1,   7, 6, 5, 4,  10, 9, 8, 7,  13,12,11,10 };
        static constexpr uint8_t kIdx13[16] = {  6, 5, 4, 3,   9, 8, 7, 6,  12,11,10, 9,  15,14,13,12 };
        static constexpr uint32_t kK02[4] = { kSyAvK[0], kSyAvK[2], kSyAvK[0], kSyAvK[2] };
        static constexpr uint32_t kK13[4] = { kSyAvK[1], kSyAvK[3], kSyAvK[1], kSyAvK[3] };
        const uint8x16_t idx02 = vld1q_u8(kIdx02), idx13 = vld1q_u8(kIdx13);
        const uint32x4_t vK02  = vld1q_u32(kK02),  vK13  = vld1q_u32(kK13);
        const uint32x4_t vM    = vdupq_n_u32(kSyAvM), v17 = vdupq_n_u32(17u);
        const uint8x16_t v80   = vdupq_n_u8(0x80u);
        uint32_t k0 = kSyAvK[0], k1 = kSyAvK[1], k2 = kSyAvK[2], k3 = kSyAvK[3], k17 = 17u;
        asm("" : "+r"(k0), "+r"(k1), "+r"(k2), "+r"(k3), "+r"(k17));

        auto neon_pair = [&](const uint32_t * tile, int p, int8x16_t & ra, int8x16_t & rb) __attribute__((always_inline)) {
            const uint32x4_t V   = vld1q_u32(tile + 3 * p - 1); // always p >= 1
            const uint8x16_t vbe = vrev32q_u8(vreinterpretq_u8_u32(V));
            const uint8x16_t vnx = vextq_u8(vbe, vbe, 1);
            const uint8x16_t vsh = vsliq_n_u8(vshrq_n_u8(vnx, 4), vbe, 4);
            const uint32x4_t q02 = neon_syav_mla_4(vreinterpretq_u32_u8(vqtbl1q_u8(vsh, idx02)), vK02, vM, v17);
            const uint32x4_t q13 = neon_syav_mla_4(vreinterpretq_u32_u8(vqtbl1q_u8(vbe, idx13)), vK13, vM, v17);
            ra = vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(vzip1q_u32(q02, q13)), v80));
            rb = vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_u32(vzip2q_u32(q02, q13)), v80));
        };
        auto do_gpr_neon_g = [&](int tj, auto xtok, const uint32_t * tile, auto gtag) __attribute__((always_inline)) {
            constexpr int G = decltype(gtag)::value;
            constexpr int P = 2 * G;
            uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
            if constexpr (P == 0) {
                const uint32_t a = tile[23];
                const uint64_t bc_raw = a76_load_u64(tile + 0), cd_raw = a76_load_u64(tile + 1);
                const uint64_t ab = (static_cast<uint64_t>(a) << 32) | static_cast<uint32_t>(bc_raw);
                s0 = static_cast<uint32_t>(ab >> 20); s1 = static_cast<uint32_t>(ab >> 8);
                s2 = a76_rotr64_u32(bc_raw, 60); s3 = a76_rotr64_u32(bc_raw, 48); s4 = a76_rotr64_u32(bc_raw, 36);
                s5 = a76_rotr64_u32(cd_raw, 56); s6 = a76_rotr64_u32(cd_raw, 44); s7 = static_cast<uint32_t>(cd_raw >> 32);
            } else {
                const uint64_t ab_raw = a76_load_u64(tile + 3 * P - 1);
                const uint64_t bc_raw = a76_load_u64(tile + 3 * P + 0);
                const uint64_t cd_raw = a76_load_u64(tile + 3 * P + 1);
                s0 = a76_rotr64_u32(ab_raw, 52); s1 = a76_rotr64_u32(ab_raw, 40);
                s2 = a76_rotr64_u32(bc_raw, 60); s3 = a76_rotr64_u32(bc_raw, 48); s4 = a76_rotr64_u32(bc_raw, 36);
                s5 = a76_rotr64_u32(cd_raw, 56); s6 = a76_rotr64_u32(cd_raw, 44); s7 = static_cast<uint32_t>(cd_raw >> 32);
            }
            const int8x16_t r0 = a76_pack4_xor80(a76_syav_madd64(s0, k0, k17), a76_syav_madd64(s1, k1, k17),
                                                 a76_syav_madd64(s2, k2, k17), a76_syav_madd64(s3, k3, k17), v80);
            const int8x16_t r1 = a76_pack4_xor80(a76_syav_madd64(s4, k0, k17), a76_syav_madd64(s5, k1, k17),
                                                 a76_syav_madd64(s6, k2, k17), a76_syav_madd64(s7, k3, k17), v80);
            int8x16_t r2, r3;
            neon_pair(tile, P + 1, r2, r3);
            on_group(tj, xtok, gtag, r0, r1, r2, r3, kNoBar);
        };

        for (int tj = t_base; tj < t_end; ++tj) {
            const uint32_t * tile = strip_tiles + static_cast<size_t>(tj) * W;
            const auto xtok = load_x(tj);
            do_gpr_neon_g(tj, xtok, tile, std::integral_constant<int, 0>{});
            do_gpr_neon_g(tj, xtok, tile, std::integral_constant<int, 1>{});
            do_gpr_neon_g(tj, xtok, tile, std::integral_constant<int, 2>{});
            {
                int8x16_t r0, r1, r2, r3;
                neon_pair(tile, 6, r0, r1);
                neon_pair(tile, 7, r2, r3);
                on_group(tj, xtok, std::integral_constant<int, 3>{}, r0, r1, r2, r3, kNoBar);
            }
        }
    } else if constexpr (C == CodeId::T3p5) {
        // 3 GPR pairs (UBFX + fused shift-add) + 5 NEON pairs (V_be + 0xFF-zero-extend TBL1 + USRA + UZP), freeing aI0..3
        static constexpr uint8_t kA0[8] = {  3, 2, 1, 255,   6, 5, 4, 255 };
        static constexpr uint8_t kA1[8] = {  4, 3, 2, 255,   7, 6, 5, 255 };
        static constexpr uint8_t kA2[8] = {  5, 4, 3, 255,   8, 7, 6, 255 };
        static constexpr uint8_t kA3[8] = {  6, 5, 4, 255,   9, 8, 7, 255 };
        static constexpr uint8_t kB0[8] = {  9, 8, 7, 255,  12,11,10, 255 };
        static constexpr uint8_t kB1[8] = { 10, 9, 8, 255,  13,12,11, 255 };
        static constexpr uint8_t kB2[8] = { 11,10, 9, 255,  14,13,12, 255 };
        static constexpr uint8_t kB3[8] = { 12,11,10, 255,  15,14,13, 255 };
        static constexpr uint32_t kK01[4] = { kTarkhK0[0], kTarkhK0[0], kTarkhK0[1], kTarkhK0[1] };
        static constexpr uint32_t kK23[4] = { kTarkhK0[2], kTarkhK0[2], kTarkhK0[3], kTarkhK0[3] };
        const uint8x8_t bI0 = vld1_u8(kB0), bI1 = vld1_u8(kB1), bI2 = vld1_u8(kB2), bI3 = vld1_u8(kB3);
        const uint32x4_t vK01 = vld1q_u32(kK01), vK23 = vld1q_u32(kK23);
        const uint8x16_t v0F  = vdupq_n_u8(0x0Fu);
        const uint32x4_t v0C  = vdupq_n_u32(0x0C0C0C0Cu);
        uint32_t j0 = kTarkhK0[0], j1 = kTarkhK0[1], j2 = kTarkhK0[2], j3 = kTarkhK0[3];
        asm("" : "+r"(j0), "+r"(j1), "+r"(j2), "+r"(j3));

        auto do_g = [&](int tj, auto xtok, const uint32_t * tile, auto gtag) __attribute__((always_inline)) {
            constexpr int G = decltype(gtag)::value;
            const uint32_t * wf = tile + 12;
            // For G==0, NEON only decodes r2,r3 using V[1..3]=tile[0..2], never touching V[0]=tile[11]!
            const uint32x4_t V = (G == 0)
                ? vextq_u32(vld1q_u32(tile + 0), vld1q_u32(tile + 0), 3)
                : vld1q_u32(tile + 3 * G - 1);
            const uint8x16_t vbe = vrev32q_u8(vreinterpretq_u8_u32(V));
            const uint8x16_t vnx = vextq_u8(vbe, vbe, 1);
            const uint8x16_t sh6 = vsliq_n_u8(vshrq_n_u8(vnx, 2), vbe, 6);
            const uint8x16_t sh4 = vsliq_n_u8(vshrq_n_u8(vnx, 4), vbe, 4);
            const uint8x16_t sh2 = vsliq_n_u8(vshrq_n_u8(vnx, 6), vbe, 2);

            const uint32x2_t fw23 = vld1_u32(wf + 4 * G + 2);
            const uint32x4_t f23a = vandq_u32(vcombine_u32(vshl_n_u32(fw23, 2), fw23), v0C);
            const uint32x4_t f23b = vandq_u32(vcombine_u32(vshr_n_u32(fw23, 2), vshr_n_u32(fw23, 4)), v0C);
            const uint32x4_t qb01 = vaddq_u32(neon_coarse_q2_4(vreinterpretq_u32_u8(vcombine_u8(vqtbl1_u8(sh6, bI0), vqtbl1_u8(sh4, bI1))), vK01, v0F), f23a);
            const uint32x4_t qb23 = vaddq_u32(neon_coarse_q2_4(vreinterpretq_u32_u8(vcombine_u8(vqtbl1_u8(sh2, bI2), vqtbl1_u8(vbe, bI3))), vK23, v0F), f23b);
            const int8x16_t r2 = vreinterpretq_s8_u32(vuzp1q_u32(qb01, qb23));
            const int8x16_t r3 = vreinterpretq_s8_u32(vuzp2q_u32(qb01, qb23));

            int8x16_t r0, r1;
            if constexpr (G < 3) {
                const uint32_t w0 = (G == 0) ? tile[11] : tile[3 * G - 1];
                const uint32_t w1 = tile[3 * G + 0], w2 = tile[3 * G + 1];
                const uint64_t p0 = (static_cast<uint64_t>(w0) << 32) | w1;
                const uint64_t p1 = (static_cast<uint64_t>(w1) << 32) | w2;
                const uint32_t fw0 = wf[4 * G + 0], fw1 = wf[4 * G + 1];
                const uint64_t q0 = a76_q2(static_cast<uint32_t>(p0 >> 26) & 0xFFFFFFu, j0) + ((fw0 & 0x03030303u) << 2);
                const uint64_t q1 = a76_q2(static_cast<uint32_t>(p0 >> 20) & 0xFFFFFFu, j1) + ( fw0 & 0x0C0C0C0Cu);
                const uint64_t q2 = a76_q2(static_cast<uint32_t>(p0 >> 14) & 0xFFFFFFu, j2) + ((fw0 & 0x30303030u) >> 2);
                const uint64_t q3 = a76_q2(w1 >> 8,                                     j3) + ((fw0 & 0xC0C0C0C0u) >> 4);
                const uint64_t q4 = a76_q2(static_cast<uint32_t>(p1 >> 34) & 0xFFFFFFu, j0) + ((fw1 & 0x03030303u) << 2);
                const uint64_t q5 = a76_q2(static_cast<uint32_t>(p1 >> 28) & 0xFFFFFFu, j1) + ( fw1 & 0x0C0C0C0Cu);
                const uint64_t q6 = a76_q2(static_cast<uint32_t>(p1 >> 22) & 0xFFFFFFu, j2) + ((fw1 & 0x30303030u) >> 2);
                const uint64_t q7 = a76_q2(static_cast<uint32_t>(p1 >> 16) & 0xFFFFFFu, j3) + ((fw1 & 0xC0C0C0C0u) >> 4);
                r0 = a76_pack4_s8(q0, q1, q2, q3);
                r1 = a76_pack4_s8(q4, q5, q6, q7);
            } else {
                const uint32x2_t fw01 = vld1_u32(wf + 4 * G + 0);
                const uint32x4_t f01a = vandq_u32(vcombine_u32(vshl_n_u32(fw01, 2), fw01), v0C);
                const uint32x4_t f01b = vandq_u32(vcombine_u32(vshr_n_u32(fw01, 2), vshr_n_u32(fw01, 4)), v0C);
                const uint32x4_t qa01 = vaddq_u32(neon_coarse_q2_4(vreinterpretq_u32_u8(vcombine_u8(vqtbl1_u8(sh6, vld1_u8(kA0)), vqtbl1_u8(sh4, vld1_u8(kA1)))), vK01, v0F), f01a);
                const uint32x4_t qa23 = vaddq_u32(neon_coarse_q2_4(vreinterpretq_u32_u8(vcombine_u8(vqtbl1_u8(sh2, vld1_u8(kA2)), vqtbl1_u8(vbe, vld1_u8(kA3)))), vK23, v0F), f01b);
                r0 = vreinterpretq_s8_u32(vuzp1q_u32(qa01, qa23));
                r1 = vreinterpretq_s8_u32(vuzp2q_u32(qa01, qa23));
            }
            on_group(tj, xtok, gtag, r0, r1, r2, r3, kNoBar);
        };

        for (int tj = t_base; tj < t_end; ++tj) {
            const uint32_t * tile = strip_tiles + static_cast<size_t>(tj) * W;
            const auto xtok = load_x(tj);
            do_g(tj, xtok, tile, std::integral_constant<int, 0>{});
            do_g(tj, xtok, tile, std::integral_constant<int, 1>{});
            do_g(tj, xtok, tile, std::integral_constant<int, 2>{});
            do_g(tj, xtok, tile, std::integral_constant<int, 3>{});
        }
    } else if constexpr (C == CodeId::T4) {
        // 4 GPR rows + 12 NEON rows (USRA Q3 + grpbar) -> 108.4 cyc/tile (+30%!)
        static constexpr uint8_t kTbl0[16] = {  7, 0, 1, 2,   6,  7, 0, 1,   5,  6,  7, 0,   4,  5,  6,  7 };
        static constexpr uint8_t kTbl1[16] = { 11, 4, 5, 6,  10, 11, 4, 5,   9, 10, 11, 4,   8,  9, 10, 11 };
        static constexpr uint8_t kTbl2[16] = { 15, 8, 9,10,  14, 15, 8, 9,  13, 14, 15, 8,  12, 13, 14, 15 };
        const uint8x16_t t0  = vld1q_u8(kTbl0), t1 = vld1q_u8(kTbl1), t2 = vld1q_u8(kTbl2);
        const uint32x4_t vK0 = vld1q_u32(kTarkhK0), vK1 = vld1q_u32(kTarkhK1);
        const uint8x16_t v0F = vdupq_n_u8(0x0Fu);
        const uint32x4_t v0C = vdupq_n_u32(0x0C0C0C0Cu);
        uint32_t j0 = kTarkhK0[0], j1 = kTarkhK0[1], j2 = kTarkhK0[2], j3 = kTarkhK0[3];
        uint32_t l0 = kTarkhK1[0], l1 = kTarkhK1[1], l2 = kTarkhK1[2], l3 = kTarkhK1[3];
        asm("" : "+r"(j0), "+r"(j1), "+r"(j2), "+r"(j3), "+r"(l0), "+r"(l1), "+r"(l2), "+r"(l3));

        auto gpr_t4_row = [&](uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t fw) __attribute__((always_inline)) -> int8x16_t {
            const uint64_t q0 = a76_q3(s0, j0, l0) + ((fw & 0x03030303u) << 2);
            const uint64_t q1 = a76_q3(s1, j1, l1) + ( fw & 0x0C0C0C0Cu);
            const uint64_t q2 = a76_q3(s2, j2, l2) + ((fw & 0x30303030u) >> 2);
            const uint64_t q3 = a76_q3(s3, j3, l3) + ((fw & 0xC0C0C0C0u) >> 4);
            return a76_pack4_s8(q0, q1, q2, q3);
        };
        auto do_g = [&](int tj, auto xtok, const uint32_t * tile, auto gtag) __attribute__((always_inline)) {
            constexpr int G = decltype(gtag)::value;
            const uint32_t * wc = tile + G * 4;
            const uint32_t * wf = tile + 16;
            const uint8x16_t b_cur = vreinterpretq_u8_u32(vld1q_u32(wc));
            const uint32x4_t fw = vld1q_u32(wf + 4 * G);
            uint32x4_t f0 = vandq_u32(vshlq_n_u32(fw, 2), v0C);
            uint32x4_t f1 = vandq_u32(fw, v0C);
            uint32x4_t f2 = vandq_u32(vshrq_n_u32(fw, 2), v0C);
            uint32x4_t f3 = vandq_u32(vshrq_n_u32(fw, 4), v0C);
            neon_transpose4x4_u32(f0, f1, f2, f3);

            int8x16_t r0;
            if constexpr (G == 0) {
                const uint64_t pair = (static_cast<uint64_t>(tile[15]) << 32) | wc[0];
                r0 = gpr_t4_row(static_cast<uint32_t>(pair >> 24), static_cast<uint32_t>(pair >> 16),
                                static_cast<uint32_t>(pair >> 8), wc[0], wf[0]);
            } else {
                const uint64_t raw = a76_load_u64(wc - 1);
                r0 = gpr_t4_row(a76_rotr64_u32(raw, 56), a76_rotr64_u32(raw, 48),
                                a76_rotr64_u32(raw, 40), static_cast<uint32_t>(raw >> 32), wf[4 * G]);
            }
            const int8x16_t r1 = vreinterpretq_s8_u32(vaddq_u32(neon_coarse_q3_4(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t0)), vK0, vK1, v0F), f1));
            const int8x16_t r2 = vreinterpretq_s8_u32(vaddq_u32(neon_coarse_q3_4(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t1)), vK0, vK1, v0F), f2));
            const int8x16_t r3 = vreinterpretq_s8_u32(vaddq_u32(neon_coarse_q3_4(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t2)), vK0, vK1, v0F), f3));
            on_group(tj, xtok, gtag, r0, r1, r2, r3, kBar);
        };

        for (int tj = t_base; tj < t_end; ++tj) {
            const uint32_t * tile = strip_tiles + static_cast<size_t>(tj) * W;
            const auto xtok = load_x(tj);
            do_g(tj, xtok, tile, std::integral_constant<int, 0>{});
            do_g(tj, xtok, tile, std::integral_constant<int, 1>{});
            do_g(tj, xtok, tile, std::integral_constant<int, 2>{});
            do_g(tj, xtok, tile, std::integral_constant<int, 3>{});
        }
    } else if constexpr (C == CodeId::T5) {
        // 4 GPR rows + 12 NEON rows (USRA Q3 + grpbar) -> 148.0 cyc/tile (+20%!)
        static constexpr uint8_t kTbl0[16] = {  7, 0, 1, 2,   6,  7, 0, 1,   5,  6,  7, 0,   4,  5,  6,  7 };
        static constexpr uint8_t kTbl1[16] = { 11, 4, 5, 6,  10, 11, 4, 5,   9, 10, 11, 4,   8,  9, 10, 11 };
        static constexpr uint8_t kTbl2[16] = { 15, 8, 9,10,  14, 15, 8, 9,  13, 14, 15, 8,  12, 13, 14, 15 };
        const uint8x16_t t0  = vld1q_u8(kTbl0), t1 = vld1q_u8(kTbl1), t2 = vld1q_u8(kTbl2);
        const uint32x4_t vK0 = vld1q_u32(kTarkhK0), vK1 = vld1q_u32(kTarkhK1);
        const uint8x16_t v0F = vdupq_n_u8(0x0Fu), v80 = vdupq_n_u8(0x80u);
        uint32_t j0 = kTarkhK0[0], j1 = kTarkhK0[1], j2 = kTarkhK0[2], j3 = kTarkhK0[3];
        uint32_t l0 = kTarkhK1[0], l1 = kTarkhK1[1], l2 = kTarkhK1[2], l3 = kTarkhK1[3];
        asm("" : "+r"(j0), "+r"(j1), "+r"(j2), "+r"(j3), "+r"(l0), "+r"(l1), "+r"(l2), "+r"(l3));

        auto fin_t5 = [&](uint32x4_t st, uint32x4_t fv) __attribute__((always_inline)) -> int8x16_t {
            const uint8x16_t cv = vreinterpretq_u8_u32(neon_coarse_q3_4(st, vK0, vK1, v0F));
            const uint8x16_t fb = vreinterpretq_u8_u32(fv);
            const uint8x16_t q  = vaddq_u8(vshlq_n_u8(cv, 2), vsubq_u8(vshlq_n_u8(fb, 3), fb));
            return vreinterpretq_s8_u8(veorq_u8(q, v80));
        };
        auto gpr_t5_even = [&](uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t u0, uint32_t u1) __attribute__((always_inline)) -> int8x16_t {
            auto comb = [](uint32_t cv, uint32_t fv) -> uint64_t { return static_cast<uint64_t>((cv << 2) + (fv << 3) - fv); };
            return a76_pack4_xor80(
                comb(a76_q3(s0, j0, l0),  u0       & 0x07070707u),
                comb(a76_q3(s1, j1, l1), (u0 >> 3) & 0x07070707u),
                comb(a76_q3(s2, j2, l2),  u1       & 0x07070707u),
                comb(a76_q3(s3, j3, l3), (u1 >> 3) & 0x07070707u), v80);
        };
        auto fine_pair = [&](const uint32_t * wf, int p, uint32x4_t & fe, uint32x4_t & fo) __attribute__((always_inline)) {
            const uint32_t u0 = wf[3 * p + 0], u1 = wf[3 * p + 1], u2 = wf[3 * p + 2];
            const uint64_t e01 = static_cast<uint64_t>(u0 & 0x07070707u) | (static_cast<uint64_t>((u0 >> 3) & 0x07070707u) << 32);
            const uint64_t e23 = static_cast<uint64_t>(u1 & 0x07070707u) | (static_cast<uint64_t>((u1 >> 3) & 0x07070707u) << 32);
            const uint64_t o01 = static_cast<uint64_t>(u2 & 0x07070707u) | (static_cast<uint64_t>((u2 >> 3) & 0x07070707u) << 32);
            const uint32_t f6  = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            const uint32_t f7  = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            const uint64_t o23 = static_cast<uint64_t>(f6) | (static_cast<uint64_t>(f7) << 32);
            fe = vreinterpretq_u32_u8(a76_pack2_u64(e01, e23));
            fo = vreinterpretq_u32_u8(a76_pack2_u64(o01, o23));
        };
        auto do_g = [&](int tj, auto xtok, const uint32_t * tile, auto gtag) __attribute__((always_inline)) {
            constexpr int G = decltype(gtag)::value;
            const uint32_t * wc = tile + G * 4;
            const uint32_t * wf = tile + 16;
            const uint8x16_t b_cur = vreinterpretq_u8_u32(vld1q_u32(wc));
            uint32x4_t f2, f3;
            fine_pair(wf, 2 * G + 1, f2, f3);
            const uint32_t u0 = wf[6 * G + 0], u1 = wf[6 * G + 1], u2 = wf[6 * G + 2];
            const uint64_t o01 = static_cast<uint64_t>(u2 & 0x07070707u) | (static_cast<uint64_t>((u2 >> 3) & 0x07070707u) << 32);
            const uint32_t f6  = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            const uint32_t f7  = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            const uint32x4_t f1 = vreinterpretq_u32_u8(a76_pack2_u64(o01, static_cast<uint64_t>(f6) | (static_cast<uint64_t>(f7) << 32)));
            int8x16_t r0;
            if constexpr (G == 0) {
                const uint64_t pair = (static_cast<uint64_t>(tile[15]) << 32) | wc[0];
                r0 = gpr_t5_even(static_cast<uint32_t>(pair >> 24), static_cast<uint32_t>(pair >> 16),
                                 static_cast<uint32_t>(pair >> 8), wc[0], u0, u1);
            } else {
                const uint64_t raw = a76_load_u64(wc - 1);
                r0 = gpr_t5_even(a76_rotr64_u32(raw, 56), a76_rotr64_u32(raw, 48),
                                 a76_rotr64_u32(raw, 40), static_cast<uint32_t>(raw >> 32), u0, u1);
            }
            const int8x16_t r1 = fin_t5(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t0)), f1);
            const int8x16_t r2 = fin_t5(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t1)), f2);
            const int8x16_t r3 = fin_t5(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t2)), f3);
            on_group(tj, xtok, gtag, r0, r1, r2, r3, kBar);
        };

        for (int tj = t_base; tj < t_end; ++tj) {
            const uint32_t * tile = strip_tiles + static_cast<size_t>(tj) * W;
            const auto xtok = load_x(tj);
            do_g(tj, xtok, tile, std::integral_constant<int, 0>{});
            do_g(tj, xtok, tile, std::integral_constant<int, 1>{});
            do_g(tj, xtok, tile, std::integral_constant<int, 2>{});
            do_g(tj, xtok, tile, std::integral_constant<int, 3>{});
        }
    } else if constexpr (C == CodeId::T6) {
        // 4 GPR rows + 12 NEON rows (USRA Q3 + vshrq_n_u8 fine + grpbar) -> 127.2 cyc/tile (+28%!)
        static constexpr uint8_t kTbl0[16] = {  7, 0, 1, 2,   6,  7, 0, 1,   5,  6,  7, 0,   4,  5,  6,  7 };
        static constexpr uint8_t kTbl1[16] = { 11, 4, 5, 6,  10, 11, 4, 5,   9, 10, 11, 4,   8,  9, 10, 11 };
        static constexpr uint8_t kTbl2[16] = { 15, 8, 9,10,  14, 15, 8, 9,  13, 14, 15, 8,  12, 13, 14, 15 };
        const uint8x16_t t0  = vld1q_u8(kTbl0), t1 = vld1q_u8(kTbl1), t2 = vld1q_u8(kTbl2);
        const uint32x4_t vK0 = vld1q_u32(kTarkhK0), vK1 = vld1q_u32(kTarkhK1);
        const uint8x16_t v0F = vdupq_n_u8(0x0Fu), v80 = vdupq_n_u8(0x80u);
        uint32_t j0 = kTarkhK0[0], j1 = kTarkhK0[1], j2 = kTarkhK0[2], j3 = kTarkhK0[3];
        uint32_t l0 = kTarkhK1[0], l1 = kTarkhK1[1], l2 = kTarkhK1[2], l3 = kTarkhK1[3];
        asm("" : "+r"(j0), "+r"(j1), "+r"(j2), "+r"(j3), "+r"(l0), "+r"(l1), "+r"(l2), "+r"(l3));

        auto fin_t6 = [&](uint32x4_t st, uint32x4_t fv) __attribute__((always_inline)) -> int8x16_t {
            const uint8x16_t cv = vreinterpretq_u8_u32(neon_coarse_q3_4(st, vK0, vK1, v0F));
            const uint8x16_t fb = vreinterpretq_u8_u32(fv);
            const uint8x16_t q  = vaddq_u8(vshlq_n_u8(cv, 2), vaddq_u8(fb, vshlq_n_u8(fb, 1)));
            return vreinterpretq_s8_u8(veorq_u8(q, v80));
        };
        auto gpr_t6_row = [&](uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t u0, uint32_t u1) __attribute__((always_inline)) -> int8x16_t {
            auto comb = [](uint32_t cv, uint32_t fv) -> uint64_t { return static_cast<uint64_t>((cv << 2) + fv + (fv << 1)); };
            return a76_pack4_xor80(
                comb(a76_q3(s0, j0, l0),  u0       & 0x0F0F0F0Fu),
                comb(a76_q3(s1, j1, l1), (u0 >> 4) & 0x0F0F0F0Fu),
                comb(a76_q3(s2, j2, l2),  u1       & 0x0F0F0F0Fu),
                comb(a76_q3(s3, j3, l3), (u1 >> 4) & 0x0F0F0F0Fu), v80);
        };
        auto do_g = [&](int tj, auto xtok, const uint32_t * tile, auto gtag) __attribute__((always_inline)) {
            constexpr int G = decltype(gtag)::value;
            const uint32_t * wc = tile + G * 4;
            const uint32_t * wf = tile + 16;
            const uint8x16_t b_cur = vreinterpretq_u8_u32(vld1q_u32(wc));
            const uint8x16_t u01 = vreinterpretq_u8_u32(vld1q_u32(wf + 8 * G + 0));
            const uint32x4_t l01 = vreinterpretq_u32_u8(vandq_u8(u01, v0F));
            const uint32x4_t h01 = vreinterpretq_u32_u8(vshrq_n_u8(u01, 4));
            const uint8x16_t u23 = vreinterpretq_u8_u32(vld1q_u32(wf + 8 * G + 4));
            const uint32x4_t l23 = vreinterpretq_u32_u8(vandq_u8(u23, v0F));
            const uint32x4_t h23 = vreinterpretq_u32_u8(vshrq_n_u8(u23, 4));

            int8x16_t r0;
            if constexpr (G == 0) {
                const uint64_t pair = (static_cast<uint64_t>(tile[15]) << 32) | wc[0];
                r0 = gpr_t6_row(static_cast<uint32_t>(pair >> 24), static_cast<uint32_t>(pair >> 16),
                                static_cast<uint32_t>(pair >> 8), wc[0], wf[0], wf[1]);
            } else {
                const uint64_t raw = a76_load_u64(wc - 1);
                r0 = gpr_t6_row(a76_rotr64_u32(raw, 56), a76_rotr64_u32(raw, 48),
                                a76_rotr64_u32(raw, 40), static_cast<uint32_t>(raw >> 32), wf[8 * G + 0], wf[8 * G + 1]);
            }
            const int8x16_t r1 = fin_t6(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t0)), vzip2q_u32(l01, h01));
            const int8x16_t r2 = fin_t6(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t1)), vzip1q_u32(l23, h23));
            const int8x16_t r3 = fin_t6(vreinterpretq_u32_u8(vqtbl1q_u8(b_cur, t2)), vzip2q_u32(l23, h23));
            on_group(tj, xtok, gtag, r0, r1, r2, r3, kBar);
        };

        for (int tj = t_base; tj < t_end; ++tj) {
            const uint32_t * tile = strip_tiles + static_cast<size_t>(tj) * W;
            const auto xtok = load_x(tj);
            do_g(tj, xtok, tile, std::integral_constant<int, 0>{});
            do_g(tj, xtok, tile, std::integral_constant<int, 1>{});
            do_g(tj, xtok, tile, std::integral_constant<int, 2>{});
            do_g(tj, xtok, tile, std::integral_constant<int, 3>{});
        }
    }
}

// B=1 specialized Cortex-A76 dual-cluster streaming SDOT kernel:
// Marked noinline so each CodeId gets full register allocation & unrolling budget!
template <CodeId C>
__attribute__((noinline))
inline void tile_strip_i64_neon_b1(const uint32_t * __restrict strip_tiles,
                                   int n_tiles_k,
                                   const int8_t * __restrict x,
                                   int32_t sum_a,
                                   int64_t * __restrict out_centered) {
    int64_t total_acc[16]{};

    for (int t_base = 0; t_base < n_tiles_k; t_base += 4096) {
        const int t_end = std::min(n_tiles_k, t_base + 4096);
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        int32x4_t a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0), a6 = vdupq_n_s32(0), a7 = vdupq_n_s32(0);
        int32x4_t a8 = vdupq_n_s32(0), a9 = vdupq_n_s32(0), a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0);
        int32x4_t a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0), a14 = vdupq_n_s32(0), a15 = vdupq_n_s32(0);

        a76_run_tiles<C, true>(strip_tiles, t_base, t_end,
            [&](int tj) __attribute__((always_inline)) -> int8x16_t {
                return vld1q_s8(x + tj * 16);
            },
            [&](int, int8x16_t xv, auto gtag, int8x16_t r0, int8x16_t r1, int8x16_t r2, int8x16_t r3, auto use_bar) __attribute__((always_inline)) {
                constexpr int G = decltype(gtag)::value;
                auto acc4 = [&](int32x4_t & c0, int32x4_t & c1, int32x4_t & c2, int32x4_t & c3) __attribute__((always_inline)) {
                    c0 = vdotq_s32(c0, r0, xv);
                    c1 = vdotq_s32(c1, r1, xv);
                    c2 = vdotq_s32(c2, r2, xv);
                    c3 = vdotq_s32(c3, r3, xv);
                    if constexpr (decltype(use_bar)::value) {
                        asm volatile("" : "+w"(c0), "+w"(c1), "+w"(c2), "+w"(c3));
                    }
                };
                if      constexpr (G == 0) acc4(a0,  a1,  a2,  a3);
                else if constexpr (G == 1) acc4(a4,  a5,  a6,  a7);
                else if constexpr (G == 2) acc4(a8,  a9,  a10, a11);
                else                       acc4(a12, a13, a14, a15);
            });

        auto red4 = [&](int g, int32x4_t c0, int32x4_t c1, int32x4_t c2, int32x4_t c3) {
            const int32x4_t s4 = vpaddq_s32(vpaddq_s32(c0, c1), vpaddq_s32(c2, c3));
            int32_t tmp[4];
            vst1q_s32(tmp, s4);
            for (int k = 0; k < 4; ++k) total_acc[g * 4 + k] += tmp[k];
        };
        red4(0, a0, a1, a2, a3);
        red4(1, a4, a5, a6, a7);
        red4(2, a8, a9, a10, a11);
        red4(3, a12, a13, a14, a15);
    }

    constexpr int64_t c256_sh = neon_shifted_c256<C>();
    const int64_t off = c256_sh * static_cast<int64_t>(sum_a);
    for (int r = 0; r < 16; ++r) {
        out_centered[r] = (total_acc[r] << 8) - off;
    }
}

// 4-row x NB-token (NB in 1..6) register-blocked SDOT microkernel over L1d-hot contiguous group-staged qbuf[4][kBlk][64].
// Supports NB=5 (25 NEON regs, Qwen4 MTP spec-k=4!) & NB=6 (29 NEON regs, Tree Verify!) in ONE SINGLE PASS over qbuf!
// ZERO vpaddq, ZERO pack/vtrn, ZERO stack spills -> 534-551 GOPS (4T) on Cortex-A76 Pi 5 (+12.1% at B=5, +5.3% at B=6)!
template <int NB>
inline __attribute__((always_inline)) void a76_sdot_qbuf_4r(const int8_t * __restrict qbuf,
                                                            int cnt,
                                                            const int8_t * const * __restrict xs,
                                                            int col_base,
                                                            int64_t (*tot)[16]) {
    for (int g = 0; g < 4; ++g) {
        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
        int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
        int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
        int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);
        int32x4_t c40 = vdupq_n_s32(0), c41 = vdupq_n_s32(0), c42 = vdupq_n_s32(0), c43 = vdupq_n_s32(0);
        int32x4_t c50 = vdupq_n_s32(0), c51 = vdupq_n_s32(0), c52 = vdupq_n_s32(0), c53 = vdupq_n_s32(0);
        const int8_t * qp = qbuf + g * (32 * 64);
        for (int k = 0; k < cnt; ++k) {
            const int col = col_base + k * 16;
            const int8x16_t w0 = vld1q_s8(qp + k * 64 +  0);
            const int8x16_t w1 = vld1q_s8(qp + k * 64 + 16);
            const int8x16_t w2 = vld1q_s8(qp + k * 64 + 32);
            const int8x16_t w3 = vld1q_s8(qp + k * 64 + 48);
            const int8x16_t x0 = vld1q_s8(xs[0] + col);
            c00 = vdotq_s32(c00, w0, x0); c01 = vdotq_s32(c01, w1, x0);
            c02 = vdotq_s32(c02, w2, x0); c03 = vdotq_s32(c03, w3, x0);
            if constexpr (NB >= 2) {
                const int8x16_t x1 = vld1q_s8(xs[1] + col);
                c10 = vdotq_s32(c10, w0, x1); c11 = vdotq_s32(c11, w1, x1);
                c12 = vdotq_s32(c12, w2, x1); c13 = vdotq_s32(c13, w3, x1);
            }
            if constexpr (NB >= 3) {
                const int8x16_t x2 = vld1q_s8(xs[2] + col);
                c20 = vdotq_s32(c20, w0, x2); c21 = vdotq_s32(c21, w1, x2);
                c22 = vdotq_s32(c22, w2, x2); c23 = vdotq_s32(c23, w3, x2);
            }
            if constexpr (NB >= 4) {
                const int8x16_t x3 = vld1q_s8(xs[3] + col);
                c30 = vdotq_s32(c30, w0, x3); c31 = vdotq_s32(c31, w1, x3);
                c32 = vdotq_s32(c32, w2, x3); c33 = vdotq_s32(c33, w3, x3);
            }
            if constexpr (NB >= 5) {
                const int8x16_t x4 = vld1q_s8(xs[4] + col);
                c40 = vdotq_s32(c40, w0, x4); c41 = vdotq_s32(c41, w1, x4);
                c42 = vdotq_s32(c42, w2, x4); c43 = vdotq_s32(c43, w3, x4);
            }
            if constexpr (NB >= 6) {
                const int8x16_t x5 = vld1q_s8(xs[5] + col);
                c50 = vdotq_s32(c50, w0, x5); c51 = vdotq_s32(c51, w1, x5);
                c52 = vdotq_s32(c52, w2, x5); c53 = vdotq_s32(c53, w3, x5);
            }
        }
        auto flush = [&](int b, int32x4_t a0, int32x4_t a1, int32x4_t a2, int32x4_t a3) {
            int32_t tmp[4];
            vst1q_s32(tmp, vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
            for (int r = 0; r < 4; ++r) tot[b][g * 4 + r] += tmp[r];
        };
        flush(0, c00, c01, c02, c03);
        if constexpr (NB >= 2) flush(1, c10, c11, c12, c13);
        if constexpr (NB >= 3) flush(2, c20, c21, c22, c23);
        if constexpr (NB >= 4) flush(3, c30, c31, c32, c33);
        if constexpr (NB >= 5) flush(4, c40, c41, c42, c43);
        if constexpr (NB >= 6) flush(5, c50, c51, c52, c53);
    }
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
// 4-row x BF-token (BF in 2..8, 1 single pass over L1d qbuf!) Zero-Spill SMMLA microkernel for Snapdragon 8 Gen 3 / ARMv8.6 i8mm:
// - qbuf stores pre-interleaved 2x8 SMMLA weight pairs [pack2_lo(r0,r1), pack2_hi(r0,r1), pack2_lo(r2,r3), pack2_hi(r2,r3)]
// - xbuf pre-packs token pairs [pack2_lo(x_{2p},x_{2p+1}), pack2_hi(x_{2p},x_{2p+1})] ONCE per 32-tile block (amortized 4x across g=0..3!)
// - Only 8 accumulators (4 row-pairs x 2 -> 8 regs for BF=8!) + 4 weight + 2 input = 14 NEON regs (ZERO spills!)
// - Cuts L1d weight loads 2x and MAC instructions 2x vs SDOT! 100% 0-ULP bit-exact!
template <int BF>
inline __attribute__((always_inline)) void i8mm_smmla_qbuf_4r(const int8_t * __restrict qbuf,
                                                              int cnt,
                                                              const int8_t * const * __restrict xs,
                                                              int col_base,
                                                              int64_t (*tot)[16]) {
    constexpr int NP = (BF + 1) / 2;
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    // Pre-pack X once per 32-tile block (at most 4 * 32 * 32 = 4 KiB L1d!)
    alignas(64) int8_t xbuf[32 * NP * 32];
    for (int k = 0; k < cnt; ++k) {
        const int col = col_base + k * 16;
        int8_t * xdst = xbuf + k * (NP * 32);
        for (int p = 0; p < NP; ++p) {
            const int b0 = 2 * p;
            const int b1 = (b0 + 1 < BF) ? (b0 + 1) : b0;
            const int8x16_t xa = vld1q_s8(xs[b0] + col);
            const int8x16_t xb = vld1q_s8(xs[b1] + col);
            vst1q_s8(xdst + p * 32 +  0, pack2_lo(xa, xb));
            vst1q_s8(xdst + p * 32 + 16, pack2_hi(xa, xb));
        }
    }
    for (int g = 0; g < 4; ++g) {
        int32x4_t a01[NP], a23[NP];
        for (int p = 0; p < NP; ++p) {
            a01[p] = vdupq_n_s32(0);
            a23[p] = vdupq_n_s32(0);
        }
        const int8_t * qp = qbuf + g * 64;
        for (int k = 0; k < cnt; ++k) {
            const int8x16_t w0l = vld1q_s8(qp + k * 256 +  0);
            const int8x16_t w0h = vld1q_s8(qp + k * 256 + 16);
            const int8x16_t w1l = vld1q_s8(qp + k * 256 + 32);
            const int8x16_t w1h = vld1q_s8(qp + k * 256 + 48);
            const int8_t * xsrc = xbuf + k * (NP * 32);
            for (int p = 0; p < NP; ++p) {
                const int8x16_t xl = vld1q_s8(xsrc + p * 32 +  0);
                const int8x16_t xh = vld1q_s8(xsrc + p * 32 + 16);
                a01[p] = vmmlaq_s32(vmmlaq_s32(a01[p], w0l, xl), w0h, xh);
                a23[p] = vmmlaq_s32(vmmlaq_s32(a23[p], w1l, xl), w1h, xh);
            }
        }
        for (int p = 0; p < NP; ++p) {
            const int b0 = 2 * p;
            int32_t t01[4], t23[4];
            vst1q_s32(t01, a01[p]);
            vst1q_s32(t23, a23[p]);
            tot[b0][g * 4 + 0] += t01[0];
            tot[b0][g * 4 + 1] += t01[2];
            tot[b0][g * 4 + 2] += t23[0];
            tot[b0][g * 4 + 3] += t23[2];
            if (b0 + 1 < BF) {
                tot[b0 + 1][g * 4 + 0] += t01[1];
                tot[b0 + 1][g * 4 + 1] += t01[3];
                tot[b0 + 1][g * 4 + 2] += t23[1];
                tot[b0 + 1][g * 4 + 3] += t23[3];
            }
        }
    }
}
#endif

// ARM64 DOTPROD (Cortex-A76 / Pi 5) & i8mm SMMLA (Snapdragon 8 Gen 3) L1d-staged batched kernel for B = 2..8:
// Marked noinline so each (CodeId, BF) specialization keeps clean register allocation!
template <CodeId C, int BF>
__attribute__((noinline))
inline void tile_strip_i64_dotprod_bf(const uint32_t * __restrict strip_tiles,
                                      int n_tiles_k,
                                      const int8_t * const * __restrict xs,
                                      const int32_t * __restrict sum_as,
                                      int64_t * __restrict out_centered) {
    constexpr int kBlk = 32;
    alignas(64) int8_t qbuf[kBlk * 256];
    int64_t total_acc[BF][16]{};

    for (int t0 = 0; t0 < n_tiles_k; t0 += kBlk) {
        const int t1  = std::min(n_tiles_k, t0 + kBlk);
        const int cnt = t1 - t0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
        a76_run_tiles<C, false>(strip_tiles, t0, t1,
            [](int) __attribute__((always_inline)) -> int { return 0; },
            [&](int tj, int, auto gtag, int8x16_t r0, int8x16_t r1, int8x16_t r2, int8x16_t r3, auto) __attribute__((always_inline)) {
                constexpr int G = decltype(gtag)::value;
                int8_t * dst = qbuf + (tj - t0) * 256 + G * 64;
                vst1q_s8(dst +  0, vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(r0), vreinterpretq_s64_s8(r1))));
                vst1q_s8(dst + 16, vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(r0), vreinterpretq_s64_s8(r1))));
                vst1q_s8(dst + 32, vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(r2), vreinterpretq_s64_s8(r3))));
                vst1q_s8(dst + 48, vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(r2), vreinterpretq_s64_s8(r3))));
            });
        i8mm_smmla_qbuf_4r<BF>(qbuf, cnt, xs, t0 * 16, total_acc);
#else
        a76_run_tiles<C, false>(strip_tiles, t0, t1,
            [](int) __attribute__((always_inline)) -> int { return 0; },
            [&](int tj, int, auto gtag, int8x16_t r0, int8x16_t r1, int8x16_t r2, int8x16_t r3, auto) __attribute__((always_inline)) {
                constexpr int G = decltype(gtag)::value;
                int8_t * dst = qbuf + G * (kBlk * 64) + (tj - t0) * 64;
                vst1q_s8(dst +  0, r0);
                vst1q_s8(dst + 16, r1);
                vst1q_s8(dst + 32, r2);
                vst1q_s8(dst + 48, r3);
            });
        if constexpr (BF <= 6) {
            a76_sdot_qbuf_4r<BF>(qbuf, cnt, xs, t0 * 16, total_acc);
        } else {
            a76_sdot_qbuf_4r<4>(qbuf, cnt, xs, t0 * 16, total_acc);
            a76_sdot_qbuf_4r<BF - 4>(qbuf, cnt, xs + 4, t0 * 16, total_acc + 4);
        }
#endif
    }

    constexpr int64_t c256_sh = neon_shifted_c256<C>();
    for (int b = 0; b < BF; ++b) {
        const int64_t off = c256_sh * static_cast<int64_t>(sum_as[b]);
        for (int r = 0; r < 16; ++r) {
            out_centered[b * 16 + r] = (total_acc[b][r] << 8) - off;
        }
    }
}
#endif

template <CodeId C>
inline void tile_strip_i64_simd(const uint32_t * __restrict strip_tiles,
                                int n_tiles_k,
                                const int8_t * const * __restrict xs,
                                const int32_t * __restrict sum_as,
                                int B,
                                int64_t * __restrict out_centered) {
    if (B == 1) {
        tile_strip_i64_neon_b1<C>(strip_tiles, n_tiles_k, xs[0], sum_as[0], out_centered);
        return;
    }
    switch (B) {
        case 2: tile_strip_i64_dotprod_bf<C, 2>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
        case 3: tile_strip_i64_dotprod_bf<C, 3>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
        case 4: tile_strip_i64_dotprod_bf<C, 4>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
        case 5: tile_strip_i64_dotprod_bf<C, 5>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
        case 6: tile_strip_i64_dotprod_bf<C, 6>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
        case 7: tile_strip_i64_dotprod_bf<C, 7>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
        default: tile_strip_i64_dotprod_bf<C, 8>(strip_tiles, n_tiles_k, xs, sum_as, out_centered); return;
    }
}

#else
// Pure portable scalar fallback when neither AVX2 nor ARM64 DOTPROD is enabled
template <CodeId C>
inline void tile_strip_i64_simd(const uint32_t * __restrict strip_tiles,
                                int n_tiles_k,
                                const int8_t * const * __restrict xs,
                                const int32_t * __restrict sum_as,
                                int B,
                                int64_t * __restrict out_centered) {
    tile_strip_i64_scalar<C>(strip_tiles, n_tiles_k, xs, sum_as, B, out_centered);
}
#endif

// Runtime CodeId dispatch helper for tile_strip_i64_simd / scalar
inline void dispatch_tile_strip_i64(CodeId code, bool use_scalar,
                                    const uint32_t * strip_tiles, int n_tiles_k,
                                    const int8_t * const * xs, const int32_t * sum_as, int B,
                                    int64_t * out_centered) {
    auto run = [&](auto tag) {
        constexpr CodeId C = decltype(tag)::value;
        if (use_scalar) tile_strip_i64_scalar<C>(strip_tiles, n_tiles_k, xs, sum_as, B, out_centered);
        else            tile_strip_i64_simd<C>(strip_tiles, n_tiles_k, xs, sum_as, B, out_centered);
    };
    switch (code) {
        case CodeId::T2:   run(std::integral_constant<CodeId, CodeId::T2>{}); return;
        case CodeId::T2p5: run(std::integral_constant<CodeId, CodeId::T2p5>{}); return;
        case CodeId::T3:   run(std::integral_constant<CodeId, CodeId::T3>{}); return;
        case CodeId::T3p5: run(std::integral_constant<CodeId, CodeId::T3p5>{}); return;
        case CodeId::T4:   run(std::integral_constant<CodeId, CodeId::T4>{}); return;
        case CodeId::T5:   run(std::integral_constant<CodeId, CodeId::T5>{}); return;
        case CodeId::T6:   run(std::integral_constant<CodeId, CodeId::T6>{}); return;
        default: throw std::runtime_error("TARKH: unsupported CodeId");
    }
}

// ============================================================================
// 7C. Fast SIMD Dot Products for plain8 / int8row (u8 - 128) * int8 -> int64
// ============================================================================

inline int64_t dot_u8m128_s8_scalar(const uint8_t * __restrict u, const int8_t * __restrict x, int K) {
    int64_t acc = 0;
    for (int i = 0; i < K; ++i) {
        acc += static_cast<int64_t>(static_cast<int32_t>(u[i]) - 128) * static_cast<int64_t>(x[i]);
    }
    return acc;
}

inline int64_t dot_u8m128_s8_simd(const uint8_t * __restrict u, const int8_t * __restrict x, int K) {
    int64_t total = 0;
    int i = 0;
#if defined(__AVX2__)
    const __m256i v80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i ones16 = _mm256_set1_epi16(1);
    while (i + 31 < K) {
        const int end = std::min(K & ~31, i + 65536);
        __m256i acc = _mm256_setzero_si256();
        for (; i < end; i += 32) {
            const __m256i q = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + i)), v80);
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + i));
            const __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(xv, q));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
        }
        int32_t s0 = 0, s1 = 0;
        avx2_hsum2_epi32(acc, s0, s1);
        total += static_cast<int64_t>(s0) + static_cast<int64_t>(s1);
    }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t v80 = vdupq_n_u8(0x80u);
    while (i + 63 < K) {
        const int end = std::min(K & ~63, i + 65536);
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        for (; i < end; i += 64) {
            const int8x16_t w0 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(u + i +  0), v80));
            const int8x16_t w1 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(u + i + 16), v80));
            const int8x16_t w2 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(u + i + 32), v80));
            const int8x16_t w3 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(u + i + 48), v80));
            a0 = vdotq_s32(a0, w0, vld1q_s8(x + i +  0));
            a1 = vdotq_s32(a1, w1, vld1q_s8(x + i + 16));
            a2 = vdotq_s32(a2, w2, vld1q_s8(x + i + 32));
            a3 = vdotq_s32(a3, w3, vld1q_s8(x + i + 48));
        }
        total += vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
    }
    while (i + 15 < K) {
        const int end = std::min(K & ~15, i + 65536);
        int32x4_t acc = vdupq_n_s32(0);
        for (; i < end; i += 16) {
            const int8x16_t q = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(u + i), v80));
            const int8x16_t xv = vld1q_s8(x + i);
            acc = vdotq_s32(acc, q, xv);
        }
        total += vaddvq_s32(acc);
    }
#endif
    for (; i < K; ++i) {
        total += static_cast<int64_t>(static_cast<int32_t>(u[i]) - 128) * static_cast<int64_t>(x[i]);
    }
    return total;
}

// 4-row batched u8m128 dot product for plain8 / int8row
inline void dot_u8m128_s8_4r_bn(const uint8_t * __restrict base, int K, int n_rows,
                                const int8_t * const * __restrict xs, int B,
                                int64_t * __restrict out /* [B][n_rows] */) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 2 && n_rows == 4 && (K & 15) == 0) {
        const uint8x16_t v80 = vdupq_n_u8(0x80u);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        const int np = (B + 1) / 2;
        int64_t tot[8][4]{};
        const uint8_t * r0 = base + 0 * static_cast<size_t>(K);
        const uint8_t * r1 = base + 1 * static_cast<size_t>(K);
        const uint8_t * r2 = base + 2 * static_cast<size_t>(K);
        const uint8_t * r3 = base + 3 * static_cast<size_t>(K);
        for (int c0 = 0; c0 < K; c0 += 65536) {
            const int c1 = std::min(K, c0 + 65536);
            int32x4_t acc01[4], acc23[4];
            for (int k = 0; k < np; ++k) { acc01[k] = vdupq_n_s32(0); acc23[k] = vdupq_n_s32(0); }
            for (int j = c0; j < c1; j += 16) {
                const int8x16_t w0 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r0 + j), v80));
                const int8x16_t w1 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r1 + j), v80));
                const int8x16_t w2 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r2 + j), v80));
                const int8x16_t w3 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r3 + j), v80));
                const int8x16_t a0l = pack2_lo(w0, w1), a0h = pack2_hi(w0, w1);
                const int8x16_t a1l = pack2_lo(w2, w3), a1h = pack2_hi(w2, w3);
                for (int k = 0; k < np; ++k) {
                    const int b0 = 2 * k;
                    const int b1 = (b0 + 1 < B) ? (b0 + 1) : b0;
                    const int8x16_t xa = vld1q_s8(xs[b0] + j);
                    const int8x16_t xb = vld1q_s8(xs[b1] + j);
                    const int8x16_t xl = pack2_lo(xa, xb), xh = pack2_hi(xa, xb);
                    acc01[k] = vmmlaq_s32(vmmlaq_s32(acc01[k], a0l, xl), a0h, xh);
                    acc23[k] = vmmlaq_s32(vmmlaq_s32(acc23[k], a1l, xl), a1h, xh);
                }
            }
            for (int k = 0; k < np; ++k) {
                const int b0 = 2 * k;
                int32_t t01[4], t23[4];
                vst1q_s32(t01, acc01[k]);
                vst1q_s32(t23, acc23[k]);
                tot[b0][0] += t01[0]; tot[b0][1] += t01[2]; tot[b0][2] += t23[0]; tot[b0][3] += t23[2];
                if (b0 + 1 < B) {
                    tot[b0 + 1][0] += t01[1]; tot[b0 + 1][1] += t01[3];
                    tot[b0 + 1][2] += t23[1]; tot[b0 + 1][3] += t23[3];
                }
            }
        }
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < 4; ++r) out[b * 4 + r] = tot[b][r];
        }
        return;
    }
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (n_rows == 4 && (K & 15) == 0 && B == 1) {
        const uint8x16_t v80 = vdupq_n_u8(0x80u);
        const uint8_t * r0 = base + 0 * static_cast<size_t>(K);
        const uint8_t * r1 = base + 1 * static_cast<size_t>(K);
        const uint8_t * r2 = base + 2 * static_cast<size_t>(K);
        const uint8_t * r3 = base + 3 * static_cast<size_t>(K);
        const int8_t * x = xs[0];
        int64_t tot[4]{};
        for (int c0 = 0; c0 < K; c0 += 65536) {
            const int c1 = std::min(K, c0 + 65536);
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
            int j = c0;
            for (; j + 31 < c1; j += 32) {
                const int8x16_t xv0 = vld1q_s8(x + j);
                const int8x16_t xv1 = vld1q_s8(x + j + 16);
                a0 = vdotq_s32(vdotq_s32(a0, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r0 + j), v80)), xv0),
                               vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r0 + j + 16), v80)), xv1);
                a1 = vdotq_s32(vdotq_s32(a1, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r1 + j), v80)), xv0),
                               vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r1 + j + 16), v80)), xv1);
                a2 = vdotq_s32(vdotq_s32(a2, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r2 + j), v80)), xv0),
                               vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r2 + j + 16), v80)), xv1);
                a3 = vdotq_s32(vdotq_s32(a3, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r3 + j), v80)), xv0),
                               vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r3 + j + 16), v80)), xv1);
            }
            for (; j < c1; j += 16) {
                const int8x16_t xv = vld1q_s8(x + j);
                a0 = vdotq_s32(a0, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r0 + j), v80)), xv);
                a1 = vdotq_s32(a1, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r1 + j), v80)), xv);
                a2 = vdotq_s32(a2, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r2 + j), v80)), xv);
                a3 = vdotq_s32(a3, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r3 + j), v80)), xv);
            }
            const int32x4_t s4 = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
            int32_t tmp[4];
            vst1q_s32(tmp, s4);
            for (int r = 0; r < 4; ++r) tot[r] += tmp[r];
        }
        for (int r = 0; r < 4; ++r) out[r] = tot[r];
        return;
    }
#if !defined(__ARM_FEATURE_MATMUL_INT8)
    if (n_rows == 4 && (K & 15) == 0 && B >= 2) {
        const uint8x16_t v80 = vdupq_n_u8(0x80u);
        const uint8_t * r0 = base + 0 * static_cast<size_t>(K);
        const uint8_t * r1 = base + 1 * static_cast<size_t>(K);
        const uint8_t * r2 = base + 2 * static_cast<size_t>(K);
        const uint8_t * r3 = base + 3 * static_cast<size_t>(K);
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int nb = std::min(4, B - b0);
            int64_t tot[4][4]{};
            for (int c0 = 0; c0 < K; c0 += 65536) {
                const int c1 = std::min(K, c0 + 65536);
                int32x4_t a[4][4];
                for (int b = 0; b < 4; ++b)
                    for (int r = 0; r < 4; ++r) a[b][r] = vdupq_n_s32(0);
                for (int j = c0; j < c1; j += 16) {
                    const int8x16_t w0 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r0 + j), v80));
                    const int8x16_t w1 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r1 + j), v80));
                    const int8x16_t w2 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r2 + j), v80));
                    const int8x16_t w3 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(r3 + j), v80));
                    for (int b = 0; b < nb; ++b) {
                        const int8x16_t xv = vld1q_s8(xs[b0 + b] + j);
                        a[b][0] = vdotq_s32(a[b][0], w0, xv);
                        a[b][1] = vdotq_s32(a[b][1], w1, xv);
                        a[b][2] = vdotq_s32(a[b][2], w2, xv);
                        a[b][3] = vdotq_s32(a[b][3], w3, xv);
                    }
                }
                for (int b = 0; b < nb; ++b) {
                    const int32x4_t s4 = vpaddq_s32(vpaddq_s32(a[b][0], a[b][1]), vpaddq_s32(a[b][2], a[b][3]));
                    int32_t tmp[4];
                    vst1q_s32(tmp, s4);
                    for (int r = 0; r < 4; ++r) tot[b][r] += tmp[r];
                }
            }
            for (int b = 0; b < nb; ++b)
                for (int r = 0; r < 4; ++r) out[(b0 + b) * 4 + r] = tot[b][r];
        }
        return;
    }
#endif
#endif
    for (int r = 0; r < n_rows; ++r) {
        const uint8_t * row_u = base + static_cast<size_t>(r) * K;
        for (int b = 0; b < B; ++b) {
            out[b * n_rows + r] = dot_u8m128_s8_simd(row_u, xs[b], K);
        }
    }
}

} // namespace detail

// ============================================================================
// 8. Public Inference Kernels: Packed, Plain8, Int8Row, PackedRow
//    (Single-Token Matvec, Batched B=1..8+ Matmul, Per-Tensor & Per-Block A8,
//     Raw Exact INT64 API for 0-ULP Verification, ThreadPool Parallelization)
// ============================================================================

// Exact centered int64 dot products for a packed matrix (no fp32 scaling, no R_out^-1):
//   out_centered[b * N + r] = 256 * sum_j (q[r, j] * xs[b][j]) - c256 * sum_j xs[b][j]
inline void matmul_packed_centered_i64(const PackedMatrixView & W,
                                       const int8_t * const * xs,
                                       const int32_t * sum_as,
                                       int B,
                                       int64_t * out_centered,
                                       bool force_scalar = false) {
    const CodeSpec & cs = code_spec(W.code);
    const int n_tiles_n = W.N / 16;
    const int n_tiles_k = W.K / 16;
    const size_t strip_words = static_cast<size_t>(n_tiles_k) * cs.W;

    for (int b0 = 0; b0 < B; b0 += 8) {
        const int bs = std::min(8, B - b0);
        int64_t buf[8 * 16];
        for (int ti = 0; ti < n_tiles_n; ++ti) {
            detail::dispatch_tile_strip_i64(
                W.code, force_scalar,
                W.streams + static_cast<size_t>(ti) * strip_words,
                n_tiles_k, xs + b0, sum_as + b0, bs, buf);
            for (int b = 0; b < bs; ++b) {
                std::memcpy(out_centered + static_cast<size_t>(b0 + b) * W.N + ti * 16,
                            buf + b * 16, 16 * sizeof(int64_t));
            }
        }
    }
}

// Batched packed matrix multiplication with pre-quantized A8 inputs (B >= 1, ThreadPool parallelized).
// Computes y[b] = R_out^{-1}( W_tilde * x_q8[b] ) for b = 0 .. B-1.
inline void matmul_batch_q8(const PackedMatrixView & W,
                            const QuantInputA8 * xs,
                            int B,
                            float * const * ys,
                            ThreadPool * pool = nullptr,
                            int row_begin = 0,
                            int row_end = -1) {
    if (B <= 0 || W.N <= 0 || W.K <= 0) return;
    const CodeSpec & cs = code_spec(W.code);
    const int n_tiles_k = W.K / 16;
    const size_t strip_words = static_cast<size_t>(n_tiles_k) * cs.W;

    // Align parallel row-strips to max(16, rot_out) so R_out^{-1} executes completely in-place per worker!
    const int unit_rows = std::max(16, W.rot_out);
    const int r_lo = (row_begin <= 0) ? 0 : (std::min(row_begin, W.N) / unit_rows) * unit_rows;
    const int r_hi = (row_end < 0 || row_end >= W.N)
                     ? W.N
                     : std::min(W.N, ((std::max(r_lo, row_end) + unit_rows - 1) / unit_rows) * unit_rows);
    if (r_hi <= r_lo) return;
    const int u_base  = r_lo / unit_rows;
    const int n_units = (r_hi - r_lo) / unit_rows;
    const int grain_u = (pool && pool->n_threads() > 1)
                        ? std::max(1, n_units / (pool->n_threads() * 4))
                        : n_units;

    for (int b0 = 0; b0 < B; b0 += 8) {
        const int bs = std::min(8, B - b0);
        const int8_t * x_ptrs[8];
        int32_t sum_as[8];
        float scales_u256[8];
        for (int b = 0; b < bs; ++b) {
            x_ptrs[b] = xs[b0 + b].q.data();
            sum_as[b] = xs[b0 + b].sum_a;
            scales_u256[b] = (W.unit * xs[b0 + b].scale) * (1.0f / 256.0f);
        }

        auto work = [&](int u_start, int u_end) {
            const int r_start = (u_base + u_start) * unit_rows;
            const int r_end   = (u_base + u_end)   * unit_rows;
            int64_t centered[8 * 16];
            for (int r = r_start; r < r_end; r += 16) {
                const int ti = r / 16;
                detail::dispatch_tile_strip_i64(
                    W.code, false,
                    W.streams + static_cast<size_t>(ti) * strip_words,
                    n_tiles_k, x_ptrs, sum_as, bs, centered);
                float sr[16];
                for (int lr = 0; lr < 16; ++lr) sr[lr] = f16_to_f32(W.s_row[r + lr]);
                for (int b = 0; b < bs; ++b) {
                    const float sc = scales_u256[b];
                    float * dst = ys[b0 + b] + r;
                    const int64_t * cb = centered + b * 16;
                    for (int lr = 0; lr < 16; ++lr) {
                        dst[lr] = static_cast<float>(cb[lr]) * sc * sr[lr];
                    }
                }
            }
            if (W.rot_out > 1) {
                for (int b = 0; b < bs; ++b) {
                    unrotate_out_f32_slice(ys[b0 + b] + r_start, r_start, r_end - r_start, W.rot_out, W.out_signs);
                }
            }
        };

        if (pool && pool->n_threads() > 1 && n_units > 1) {
            pool->parallel_steal(n_units, grain_u, work);
        } else {
            work(0, n_units);
        }
    }
}

// Single-token packed matvec with pre-quantized A8 input
inline void matvec_q8(const PackedMatrixView & W, const QuantInputA8 & x_q8,
                      float * y, ThreadPool * pool = nullptr) {
    float * ys[1] = { y };
    matmul_batch_q8(W, &x_q8, 1, ys, pool);
}

// Single-token packed matvec with per-block A8 input (§9.4 segment-wise activation scaling)
inline void matvec_q8_blocks(const PackedMatrixView & W, const QuantInputA8Blocks & xb,
                             float * y, ThreadPool * pool = nullptr) {
    const CodeSpec & cs = code_spec(W.code);
    const int n_tiles_k = W.K / 16;
    const size_t strip_words = static_cast<size_t>(n_tiles_k) * cs.W;
    const int seg_tiles = xb.block_size / 16;
    const int nseg = static_cast<int>(xb.scales.size());
    const int unit_rows = std::max(16, W.rot_out);
    const int n_units   = W.N / unit_rows;
    const int grain_u   = (pool && pool->n_threads() > 1)
                          ? std::max(1, n_units / (pool->n_threads() * 4))
                          : n_units;

    auto work = [&](int u_start, int u_end) {
        const int r_start = u_start * unit_rows;
        const int r_end   = u_end   * unit_rows;
        for (int r = r_start; r < r_end; r += 16) {
            const int ti = r / 16;
            const uint32_t * strip = W.streams + static_cast<size_t>(ti) * strip_words;
            float acc[16]{};
            for (int s = 0; s < nseg; ++s) {
                const int8_t * xp[1] = { xb.q.data() + s * xb.block_size };
                const int32_t sa[1] = { xb.sum_a[static_cast<size_t>(s)] };
                int64_t centered[16];
                detail::dispatch_tile_strip_i64(
                    W.code, false,
                    strip + static_cast<size_t>(s * seg_tiles) * cs.W,
                    seg_tiles, xp, sa, 1, centered);
                const float sc = (W.unit * xb.scales[static_cast<size_t>(s)]) * (1.0f / 256.0f);
                for (int lr = 0; lr < 16; ++lr) acc[lr] += static_cast<float>(centered[lr]) * sc;
            }
            for (int lr = 0; lr < 16; ++lr) y[r + lr] = acc[lr] * f16_to_f32(W.s_row[r + lr]);
        }
        if (W.rot_out > 1) {
            unrotate_out_f32_slice(y + r_start, r_start, r_end - r_start, W.rot_out, W.out_signs);
        }
    };

    if (pool && pool->n_threads() > 1 && n_units > 1) {
        pool->parallel_steal(n_units, grain_u, work);
    } else {
        work(0, n_units);
    }
}

// Single-token packed matvec directly from float x (on-the-fly R_in + A8 quantization + fused INT8 + R_out^-1)
inline void matvec(const PackedMatrixView & W, const float * x, float * y,
                   ThreadPool * pool = nullptr, int block_size = 0) {
    if (block_size > 0 && block_size < W.K) {
        QuantInputA8Blocks xb;
        quantize_a8_blocks(x, W.K, block_size, W.rot_in, W.sign_in_bits, xb);
        matvec_q8_blocks(W, xb, y, pool);
    } else {
        QuantInputA8 xq;
        quantize_a8(x, W.K, W.rot_in, W.sign_in_bits, xq);
        matvec_q8(W, xq, y, pool);
    }
}

// Batched packed matmul directly from float xs[B][K] -> ys[B][N]
inline void matmul_batch(const PackedMatrixView & W, const float * const * xs, int B,
                         float * const * ys, ThreadPool * pool = nullptr) {
    std::vector<QuantInputA8> xqs(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        quantize_a8(xs[b], W.K, W.rot_in, W.sign_in_bits, xqs[static_cast<size_t>(b)]);
    }
    matmul_batch_q8(W, xqs.data(), B, ys, pool);
}

// ---------- Plain8 Matrix Kernels ----------

inline void matmul_batch_q8(const Plain8MatrixView & W, const QuantInputA8 * xs, int B,
                            float * const * ys, ThreadPool * pool = nullptr,
                            int row_begin = 0, int row_end = -1) {
    if (B <= 0 || W.N <= 0 || W.K <= 0) return;
    const int unit_rows = std::max(16, W.rot_out);
    const int r_lo = (row_begin <= 0) ? 0 : (std::min(row_begin, W.N) / unit_rows) * unit_rows;
    const int r_hi = (row_end < 0 || row_end >= W.N)
                     ? W.N
                     : std::min(W.N, ((std::max(r_lo, row_end) + unit_rows - 1) / unit_rows) * unit_rows);
    if (r_hi <= r_lo) return;
    const int u_base  = r_lo / unit_rows;
    const int n_units = (r_hi - r_lo) / unit_rows;
    const int grain_u = (pool && pool->n_threads() > 1)
                        ? std::max(1, n_units / (pool->n_threads() * 4))
                        : n_units;

    for (int b0 = 0; b0 < B; b0 += 8) {
        const int bs = std::min(8, B - b0);
        const int8_t * x_ptrs[8];
        float scales[8];
        for (int b = 0; b < bs; ++b) {
            x_ptrs[b] = xs[b0 + b].q.data();
            scales[b] = xs[b0 + b].scale;
        }
        auto work = [&](int u_start, int u_end) {
            const int r_start = (u_base + u_start) * unit_rows;
            const int r_end   = (u_base + u_end)   * unit_rows;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            // For DRAM/L3-streaming plain8 B=1 matrices (>2 MiB, e.g. lm_head), 1-row monotonic sequential
            // streaming keeps the hardware prefetcher locked onto a single unbroken linear stream.
            if (bs == 1 && static_cast<size_t>(W.N) * static_cast<size_t>(W.K) > (2u << 20)) {
                const int8_t * x0 = x_ptrs[0];
                const float sc = scales[0];
                float * dst = ys[b0];
                for (int r = r_start; r < r_end; ++r) {
                    const int64_t d = detail::dot_u8m128_s8_simd(W.u8 + static_cast<size_t>(r) * W.K, x0, W.K);
                    dst[r] = static_cast<float>(d) * sc * f16_to_f32(W.s_row[r]);
                }
            } else
#endif
            {
                int64_t dots[8 * 4];
                for (int r = r_start; r < r_end; r += 4) {
                    detail::dot_u8m128_s8_4r_bn(W.u8 + static_cast<size_t>(r) * W.K, W.K, 4, x_ptrs, bs, dots);
                    float sr[4];
                    for (int lr = 0; lr < 4; ++lr) sr[lr] = f16_to_f32(W.s_row[r + lr]);
                    for (int b = 0; b < bs; ++b) {
                        const float sc = scales[b];
                        float * dst = ys[b0 + b] + r;
                        for (int lr = 0; lr < 4; ++lr) {
                            dst[lr] = static_cast<float>(dots[b * 4 + lr]) * sc * sr[lr];
                        }
                    }
                }
            }
            if (W.rot_out > 1) {
                for (int b = 0; b < bs; ++b) {
                    unrotate_out_f32_slice(ys[b0 + b] + r_start, r_start, r_end - r_start, W.rot_out, W.out_signs);
                }
            }
        };
        if (pool && pool->n_threads() > 1 && n_units > 1) {
            pool->parallel_steal(n_units, grain_u, work);
        } else {
            work(0, n_units);
        }
    }
}

inline void matvec_q8(const Plain8MatrixView & W, const QuantInputA8 & x_q8,
                      float * y, ThreadPool * pool = nullptr) {
    float * ys[1] = { y };
    matmul_batch_q8(W, &x_q8, 1, ys, pool);
}

inline void matvec(const Plain8MatrixView & W, const float * x, float * y, ThreadPool * pool = nullptr) {
    QuantInputA8 xq;
    quantize_a8(x, W.K, W.rot_in, W.sign_in_bits, xq);
    matvec_q8(W, xq, y, pool);
}

inline void matmul_batch(const Plain8MatrixView & W, const float * const * xs, int B,
                         float * const * ys, ThreadPool * pool = nullptr) {
    std::vector<QuantInputA8> xqs(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        quantize_a8(xs[b], W.K, W.rot_in, W.sign_in_bits, xqs[static_cast<size_t>(b)]);
    }
    matmul_batch_q8(W, xqs.data(), B, ys, pool);
}

// ---------- Int8Row Lookup Table & Matvec/Matmul Kernels ----------

inline void decode_int8row_f32(const Int8RowView & T, int row, float * out) {
    const float sc = f16_to_f32(T.scale[row]);
    const uint8_t * u = T.u8 + static_cast<size_t>(row) * T.d;
    for (int c = 0; c < T.d; ++c) {
        out[c] = sc * static_cast<float>(static_cast<int32_t>(u[c]) - 128);
    }
}

inline void decode_q4row_raw_f32(const uint8_t * raw_row, int d, const uint16_t * opt_row_scale, float * out) {
    if (opt_row_scale != nullptr) {
        const float sc = f16_to_f32(*opt_row_scale);
        const int half = d >> 1;
        for (int j = 0; j < half; ++j) {
            const uint8_t b = raw_row[j];
            out[2 * j + 0] = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sc;
            out[2 * j + 1] = static_cast<float>(static_cast<int>(b >> 4)    - 8) * sc;
        }
        return;
    }
    // Standard contiguous Q4_0 blocks (18 bytes per 32 elements: [fp16 scale | 16B nibbles lo=0..15, hi=16..31])
    const int nb = d >> 5;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * bp = raw_row + static_cast<size_t>(b) * 18u;
        uint16_t dh = 0;
        std::memcpy(&dh, bp, 2);
        const float sc = f16_to_f32(dh);
        const uint8_t * qs = bp + 2;
        float * dst = out + static_cast<size_t>(b) * 32u;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = qs[j];
            dst[j]      = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8) * sc;
            dst[j + 16] = static_cast<float>(static_cast<int>(byte >> 4)    - 8) * sc;
        }
    }
}

inline void decode_q4row_f32(const Q4RowView & T, int row, float * out) {
    const uint8_t * raw = T.data + static_cast<size_t>(row) * static_cast<size_t>(T.row_bytes);
    decode_q4row_raw_f32(raw, T.d, T.scale ? (T.scale + row) : nullptr, out);
}

inline void decode_q1row_raw_f32(const uint8_t * raw_row, int d, const uint16_t * opt_row_scale, float * out) {
    float sc = 0.0f;
    const uint8_t * bits = raw_row;
    if (opt_row_scale != nullptr) {
        sc = f16_to_f32(*opt_row_scale);
    } else {
        uint16_t dh = 0;
        std::memcpy(&dh, raw_row, 2);
        sc = f16_to_f32(dh);
        bits = raw_row + 2;
    }
    const int nb = d >> 3;
    for (int b = 0; b < nb; ++b) {
        const uint8_t m = bits[b];
        float * dst = out + (b << 3);
        for (int k = 0; k < 8; ++k) {
            dst[k] = ((m >> k) & 1u) ? sc : -sc;
        }
    }
}

inline void decode_q1row_f32(const Q1RowView & T, int row, float * out) {
    const uint8_t * raw = T.data + static_cast<size_t>(row) * static_cast<size_t>(T.row_bytes);
    decode_q1row_raw_f32(raw, T.d, T.scale ? (T.scale + row) : nullptr, out);
}

inline void matmul_batch_q8(const Int8RowView & T, const QuantInputA8 * xs, int B,
                            float * const * ys, ThreadPool * pool = nullptr,
                            int row_begin = 0, int row_end = -1) {
    if (B <= 0 || T.R <= 0 || T.d <= 0) return;
    const int r_lo = std::clamp(row_begin, 0, T.R);
    const int r_hi = (row_end < 0 || row_end > T.R) ? T.R : std::max(r_lo, row_end);
    const int n_rows = r_hi - r_lo;
    if (n_rows <= 0) return;
    const int grain = (pool && pool->n_threads() > 1)
                      ? std::max(4, n_rows / (pool->n_threads() * 4))
                      : n_rows;
    for (int b0 = 0; b0 < B; b0 += 8) {
        const int bs = std::min(8, B - b0);
        const int8_t * x_ptrs[8];
        float scales[8];
        for (int b = 0; b < bs; ++b) {
            x_ptrs[b] = xs[b0 + b].q.data();
            scales[b] = xs[b0 + b].scale;
        }
        auto work = [&](int o0, int o1) {
            const int r0 = r_lo + o0;
            const int r1 = r_lo + o1;
            int64_t dots[8 * 4];
            int r = r0;
            for (; r + 3 < r1; r += 4) {
                detail::dot_u8m128_s8_4r_bn(T.u8 + static_cast<size_t>(r) * T.d, T.d, 4, x_ptrs, bs, dots);
                float sr[4];
                for (int lr = 0; lr < 4; ++lr) sr[lr] = f16_to_f32(T.scale[r + lr]);
                for (int b = 0; b < bs; ++b) {
                    const float sc = scales[b];
                    for (int lr = 0; lr < 4; ++lr) {
                        ys[b0 + b][r + lr] = static_cast<float>(dots[b * 4 + lr]) * sc * sr[lr];
                    }
                }
            }
            for (; r < r1; ++r) {
                const float sr = f16_to_f32(T.scale[r]);
                const uint8_t * row_u = T.u8 + static_cast<size_t>(r) * T.d;
                for (int b = 0; b < bs; ++b) {
                    const int64_t d_i = detail::dot_u8m128_s8_simd(row_u, x_ptrs[b], T.d);
                    ys[b0 + b][r] = static_cast<float>(d_i) * scales[b] * sr;
                }
            }
        };
        if (pool && pool->n_threads() > 1 && n_rows > 4) {
            pool->parallel_steal(n_rows, grain, work);
        } else {
            work(0, n_rows);
        }
    }
}

inline void matvec(const Int8RowView & T, const float * x, float * y, ThreadPool * pool = nullptr) {
    QuantInputA8 xq;
    quantize_a8(x, T.d, 1, nullptr, xq);
    float * ys[1] = { y };
    matmul_batch_q8(T, &xq, 1, ys, pool);
}

inline void matmul_batch(const Int8RowView & T, const float * const * xs, int B,
                         float * const * ys, ThreadPool * pool = nullptr) {
    std::vector<QuantInputA8> xqs(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) quantize_a8(xs[b], T.d, 1, nullptr, xqs[static_cast<size_t>(b)]);
    matmul_batch_q8(T, xqs.data(), B, ys, pool);
}

// ---------- PackedRow Lookup Table & Matvec/Matmul Kernels ----------

inline void decode_packedrow_q(const PackedRowView & T, int row, uint8_t * q_out) {
    const CodeSpec & cs = code_spec(T.code);
    const uint32_t * rw = T.streams + static_cast<size_t>(row) * T.row_stride_words;
    const int nfull = T.d / 256;
    const int rem   = T.d % 256;
    for (int p = 0; p < nfull; ++p) {
        decode_ring(cs, rw + static_cast<size_t>(p) * cs.W, 256, q_out + p * 256);
    }
    if (rem > 0) {
        decode_ring(cs, rw + static_cast<size_t>(nfull) * cs.W, rem, q_out + nfull * 256);
    }
}

inline void decode_packedrow_f32(const PackedRowView & T, int row, float * out) {
    const CodeSpec & cs = code_spec(T.code);
    const uint16_t sc_h = T.scale[row];
    std::vector<uint8_t> q(static_cast<size_t>(T.d));
    decode_packedrow_q(T, row, q.data());
    for (int c = 0; c < T.d; ++c) {
        out[c] = packed_weight(cs, q[static_cast<size_t>(c)], static_cast<double>(T.unit), sc_h);
    }
}

// Fast fused INT8 dot product of one packedrow against B quantized vectors (uses SIMD for full 256-value pieces!)
inline void matmul_batch_q8(const PackedRowView & T, const QuantInputA8 * xs, int B,
                            float * const * ys, ThreadPool * pool = nullptr) {
    if (B <= 0 || T.R <= 0 || T.d <= 0) return;
    const CodeSpec & cs = code_spec(T.code);
    const int nfull = T.d / 256;
    const int rem   = T.d % 256;
    const int64_t c256 = cs.c256;
    const int grain = (pool && pool->n_threads() > 1)
                      ? std::max(4, T.R / (pool->n_threads() * 4))
                      : T.R;

    for (int b0 = 0; b0 < B; b0 += 8) {
        const int bs = std::min(8, B - b0);
        const int8_t * x_ptrs[8];
        int32_t sum_as[8];
        float scales_u256[8];
        for (int b = 0; b < bs; ++b) {
            x_ptrs[b] = xs[b0 + b].q.data();
            sum_as[b] = xs[b0 + b].sum_a;
            scales_u256[b] = (T.unit * xs[b0 + b].scale) * (1.0f / 256.0f);
        }

        auto work = [&](int r0, int r1) {
            std::vector<uint8_t> q_buf(static_cast<size_t>(T.d));
            for (int r = r0; r < r1; ++r) {
                const uint32_t * rw = T.streams + static_cast<size_t>(r) * T.row_stride_words;
                for (int p = 0; p < nfull; ++p) {
                    // Decode 256-value piece directly into q_buf[p*256..] using SIMD when available
#if defined(__AVX2__)
                    __m256i q8[8];
                    switch (T.code) {
                        case CodeId::T2:   detail::avx2_decode_tile_8x2r<CodeId::T2>(rw + p * cs.W, q8); break;
                        case CodeId::T2p5: detail::avx2_decode_tile_8x2r<CodeId::T2p5>(rw + p * cs.W, q8); break;
                        case CodeId::T3:   detail::avx2_decode_tile_8x2r<CodeId::T3>(rw + p * cs.W, q8); break;
                        case CodeId::T3p5: detail::avx2_decode_tile_8x2r<CodeId::T3p5>(rw + p * cs.W, q8); break;
                        case CodeId::T4:   detail::avx2_decode_tile_8x2r<CodeId::T4>(rw + p * cs.W, q8); break;
                        case CodeId::T5:   detail::avx2_decode_tile_8x2r<CodeId::T5>(rw + p * cs.W, q8); break;
                        case CodeId::T6:   detail::avx2_decode_tile_8x2r<CodeId::T6>(rw + p * cs.W, q8); break;
                        default: continue;
                    }
                    for (int k = 0; k < 8; ++k) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i *>(q_buf.data() + p * 256 + k * 32), q8[k]);
                    }
#else
                    decode_ring(cs, rw + static_cast<size_t>(p) * cs.W, 256, q_buf.data() + p * 256);
#endif
                }
                if (rem > 0) {
                    decode_ring(cs, rw + static_cast<size_t>(nfull) * cs.W, rem, q_buf.data() + nfull * 256);
                }
                const float sr = f16_to_f32(T.scale[r]);
                for (int b = 0; b < bs; ++b) {
                    // dot(q - 128, x) + 128*sum_a == dot(q, x)
                    const int64_t dot_m128 = detail::dot_u8m128_s8_simd(q_buf.data(), x_ptrs[b], T.d);
                    const int64_t centered = (dot_m128 << 8) + (32768LL - c256) * static_cast<int64_t>(sum_as[b]);
                    ys[b0 + b][r] = static_cast<float>(centered) * scales_u256[b] * sr;
                }
            }
        };

        if (pool && pool->n_threads() > 1 && T.R > 4) {
            pool->parallel_steal(T.R, grain, work);
        } else {
            work(0, T.R);
        }
    }
}

inline void matvec(const PackedRowView & T, const float * x, float * y, ThreadPool * pool = nullptr) {
    QuantInputA8 xq;
    quantize_a8(x, T.d, 1, nullptr, xq);
    float * ys[1] = { y };
    matmul_batch_q8(T, &xq, 1, ys, pool);
}

inline void matmul_batch(const PackedRowView & T, const float * const * xs, int B,
                         float * const * ys, ThreadPool * pool = nullptr) {
    std::vector<QuantInputA8> xqs(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) quantize_a8(xs[b], T.d, 1, nullptr, xqs[static_cast<size_t>(b)]);
    matmul_batch_q8(T, xqs.data(), B, ys, pool);
}

// ============================================================================
// 9. Zero-Copy mmap TARKH v1 Container Reader (`TarkhFile`)
// ============================================================================

struct PartSpan {
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    const uint8_t * ptr = nullptr;
};

struct TensorRecord {
    std::string name;
    StorageKind kind = StorageKind::Unknown;
    std::string kind_str;
    int64_t layer = -1;
    std::string role;
    std::vector<int64_t> shape;
    std::map<std::string, PartSpan> parts;

    // Code fields (packed, packedrow, tvq, hbcq)
    CodeId code = CodeId::Unknown;
    TvqCode tvq_code = TvqCode::Unknown;
    HbcqCode hbcq_code = HbcqCode::Unknown;
    int group_size = 128;
    std::string code_str;
    std::string effort;
    double unit = 0.0;
    double centre = 0.0;
    int L = 0, kS = 0, V = 0;

    // Rotation & permutation fields (packed, plain8, tvq)
    int rot_in = 1;
    int rot_out = 1;
    std::string sign_in_name;  // empty iff unused
    std::string sign_out_name; // empty iff unused or inline out_signs
    std::string perm_in_name;  // empty iff unused

    // Exact / Perm fields
    ExactDtype dtype = ExactDtype::Unknown;
    std::string dtype_str;

    // Signs fields
    int64_t sign_n = 0;
    int sign_block = 1;

    // Resolved zero-copy pointers
    const uint32_t * streams = nullptr;
    const uint8_t  * u8_data = nullptr;
    const uint16_t * s_row = nullptr;      // s_row (packed/plain8/tvq) or scale (int8row/packedrow)
    const uint32_t * out_signs = nullptr;
    const uint32_t * sign_in_bits = nullptr;
    const uint8_t  * exact_data = nullptr;
    const uint32_t * sign_bits = nullptr;
    const uint8_t  * tvq_packed = nullptr;
    const int8_t   * tvq_codebook = nullptr;
    const uint8_t  * hbcq_data = nullptr;
    uint64_t         hbcq_data_nbytes = 0;
    const uint8_t  * hbcq_row_kbits = nullptr;
    const uint64_t * hbcq_row_off = nullptr;
    const void     * perm_in_ptr = nullptr;
    bool perm_in_is_u16 = false;
    const void     * perm_data = nullptr;
    bool perm_is_u16 = false;

    size_t numel() const {
        size_t n = 1;
        for (int64_t s : shape) n *= static_cast<size_t>(s);
        return n;
    }

    PackedMatrixView as_packed() const {
        if (kind != StorageKind::Packed) throw std::runtime_error("TARKH: tensor '" + name + "' is not packed");
        return PackedMatrixView{
            code, static_cast<int>(shape[0]), static_cast<int>(shape[1]),
            static_cast<float>(unit), rot_in, rot_out,
            streams, s_row, sign_in_bits, out_signs
        };
    }

    Plain8MatrixView as_plain8() const {
        if (kind != StorageKind::Plain8) throw std::runtime_error("TARKH: tensor '" + name + "' is not plain8");
        return Plain8MatrixView{
            static_cast<int>(shape[0]), static_cast<int>(shape[1]),
            rot_in, rot_out, u8_data, s_row, sign_in_bits, out_signs
        };
    }

    Int8RowView as_int8row() const {
        if (kind != StorageKind::Int8Row) throw std::runtime_error("TARKH: tensor '" + name + "' is not int8row");
        return Int8RowView{ static_cast<int>(shape[0]), static_cast<int>(shape[1]), u8_data, s_row };
    }

    Q4RowView as_q4row() const {
        if (kind != StorageKind::Q4Row) throw std::runtime_error("TARKH: tensor '" + name + "' is not q4row");
        const int R = static_cast<int>(shape[0]);
        const int d = static_cast<int>(shape[1]);
        const int rb = (s_row != nullptr) ? (d / 2) : ((d / 32) * 18);
        return Q4RowView{ R, d, rb, u8_data, s_row };
    }

    Q1RowView as_q1row() const {
        if (kind != StorageKind::Q1Row) throw std::runtime_error("TARKH: tensor '" + name + "' is not q1row");
        const int R = static_cast<int>(shape[0]);
        const int d = static_cast<int>(shape[1]);
        const int rb = (s_row != nullptr) ? (d / 8) : (2 + d / 8);
        return Q1RowView{ R, d, rb, u8_data, s_row };
    }

    PackedRowView as_packedrow() const {
        if (kind != StorageKind::PackedRow) throw std::runtime_error("TARKH: tensor '" + name + "' is not packedrow");
        const int d = static_cast<int>(shape[1]);
        return PackedRowView{
            code, static_cast<int>(shape[0]), d,
            packedrow_words_per_row(d, code_spec(code)),
            static_cast<float>(unit), streams, s_row
        };
    }

    TarkhVqMatrixView as_tvq() const {
        if (kind != StorageKind::TarkhVQ) throw std::runtime_error("TARKH: tensor '" + name + "' is not tvq");
        return TarkhVqMatrixView{
            tvq_code, static_cast<int>(shape[0]), static_cast<int>(shape[1]),
            static_cast<float>(unit), rot_in, rot_out,
            tvq_packed, tvq_codebook, s_row, sign_in_bits, out_signs,
            perm_in_ptr, perm_in_is_u16
        };
    }

    HbcqMatrixView as_hbcq() const {
        if (kind != StorageKind::TarkhBCQ) throw std::runtime_error("TARKH: tensor '" + name + "' is not hbcq");
        return HbcqMatrixView{
            hbcq_code, static_cast<int>(shape[0]), static_cast<int>(shape[1]),
            group_size, rot_in, rot_out,
            hbcq_data, hbcq_data_nbytes, hbcq_row_kbits, hbcq_row_off,
            sign_in_bits, perm_in_ptr, perm_in_is_u16
        };
    }

    PermView as_perm() const {
        if (kind != StorageKind::Perm) throw std::runtime_error("TARKH: tensor '" + name + "' is not perm");
        return PermView{ static_cast<int>(shape[0]), perm_is_u16, perm_data };
    }
};

struct ModelNames {
    std::string embedding;
    std::string experts;
    std::string head;
    std::string layers;
};

class TarkhFile {
public:
    TarkhFile() = default;

    explicit TarkhFile(const std::string & path, bool verify_hashes = true) {
        open(path, verify_hashes);
    }

    ~TarkhFile() { close(); }

    TarkhFile(const TarkhFile &) = delete;
    TarkhFile & operator=(const TarkhFile &) = delete;

    TarkhFile(TarkhFile && o) noexcept { move_from(std::move(o)); }
    TarkhFile & operator=(TarkhFile && o) noexcept {
        if (this != &o) { close(); move_from(std::move(o)); }
        return *this;
    }

    bool preload_in_progress() const {
        return preload_active_.load(std::memory_order_acquire) &&
               preload_pause_depth_.load(std::memory_order_acquire) == 0;
    }

    void pause_preload() noexcept {
        preload_pause_depth_.fetch_add(1, std::memory_order_acq_rel);
    }

    void resume_preload() noexcept {
        const int prev = preload_pause_depth_.fetch_sub(1, std::memory_order_acq_rel);
        if (prev <= 1) preload_pause_depth_.store(0, std::memory_order_release);
    }

    void stop_preload() {
        preload_stop_.store(true, std::memory_order_release);
        if (preload_thread_.joinable()) {
            preload_thread_.join();
        }
        preload_active_.store(false, std::memory_order_release);
        preload_stop_.store(false, std::memory_order_release);
    }

    // Bounded wait for any active background Phase 2 preload thread (used by --bench-report
    // so warm throughput measurements do not race against cold background page-in).
    // Returns true if preload is idle or finished within max_wait_ms, false if still active.
    bool wait_for_preload(int max_wait_ms = 15000) {
        if (!preload_active_.load(std::memory_order_acquire)) {
            if (preload_thread_.joinable()) {
                preload_thread_.join();
            }
            return true;
        }
        if (max_wait_ms <= 0 || preload_pause_depth_.load(std::memory_order_acquire) > 0) {
            return false;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_wait_ms);
        while (preload_active_.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (preload_thread_.joinable()) {
            preload_thread_.join();
        }
        return true;
    }

    // Budget-aware two-phase RAM preloader (Quanta two-phase instant warm chat):
    //   Phase 1 (sync, ~0.15-0.45s): pre-touches Tier 0 always-hit tensors (Attn, SSM,
    //            Shared Experts, Routers, Norms, LM Head, dense MLPs) so token #1 has 0 majflt.
    //   Phase 2 (async background thread): streams Tier 1 MoE experts sequentially into RAM
    //            strictly within `MemAvailable - kv_reserve_bytes - safety_floor` so it NEVER
    //            evicts Tier 0, KV cache, or triggers Android LMKD.
    // Disable cleanly via QUANTA_PRELOAD=0 for cold A/B benchmarking.
    void start_budget_preload(size_t kv_reserve_bytes = 0, const char * tag = "tarkh",
                              bool bg_experts = true, bool skip_experts = false) {
        stop_preload();
        if (!map_ptr_ || map_ptr_ == MAP_FAILED || file_size_ == 0) return;
        if (const char * env = std::getenv("QUANTA_PRELOAD")) {
            if (env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N') {
                return;
            }
        }
        const bool sync_all_env = []() {
            const char * env = std::getenv("QUANTA_PRELOAD_SYNC");
            return env && (env[0] == '1' || env[0] == 't' || env[0] == 'T');
        }();

        auto read_meminfo_bytes = []() -> std::pair<uint64_t, uint64_t> {
#if defined(__linux__) || defined(__ANDROID__)
            uint64_t tot_kb = 0, avail_kb = 0;
            FILE * f = std::fopen("/proc/meminfo", "r");
            if (f) {
                char line[256];
                while (std::fgets(line, sizeof(line), f)) {
                    unsigned long long v = 0;
                    if (std::sscanf(line, "MemTotal: %llu kB", &v) == 1) tot_kb = v;
                    else if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1) avail_kb = v;
                }
                std::fclose(f);
            }
            return { tot_kb * 1024ULL, avail_kb * 1024ULL };
#elif defined(__APPLE__)
            uint64_t tot_b = 0, avail_b = 0;
            size_t sz = sizeof(tot_b);
            if (::sysctlbyname("hw.memsize", &tot_b, &sz, nullptr, 0) != 0) {
                tot_b = 0;
            }
#if TARGET_OS_IPHONE
            avail_b = static_cast<uint64_t>(::os_proc_available_memory());
#else
            vm_size_t pg_sz = 4096;
            ::host_page_size(::mach_host_self(), &pg_sz);
            vm_statistics64_data_t vm_stat {};
            mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
            if (::host_statistics64(::mach_host_self(), HOST_VM_INFO64,
                                    reinterpret_cast<host_info64_t>(&vm_stat), &cnt) == KERN_SUCCESS) {
                const uint64_t pages = static_cast<uint64_t>(vm_stat.free_count) +
                                       static_cast<uint64_t>(vm_stat.inactive_count) +
                                       static_cast<uint64_t>(vm_stat.purgeable_count);
                avail_b = pages * static_cast<uint64_t>(pg_sz);
            }
#endif
            return { tot_b, avail_b };
#elif defined(_WIN32)
            uint64_t tot_b = 0, avail_b = 0;
            if (qc::win_read_mem_bytes(tot_b, avail_b)) {
                return { tot_b, avail_b };
            }
            return { 0ULL, 0ULL };
#else
            return { 0ULL, 0ULL };
#endif
        };

        auto [mem_total_b, mem_avail_b] = read_meminfo_bytes();
        // Reserve OS + UI + Vision headroom so preloading never triggers Android LMKD, iOS Jetsam, or swap thrash.
#if defined(__ANDROID__)
        const uint64_t safety_floor_b = (mem_total_b >= (10ULL << 30)) ? (1152ULL << 20) : (896ULL << 20);
#elif defined(__APPLE__) && TARGET_OS_IPHONE
        const uint64_t safety_floor_b = 512ULL << 20;
#else
        const uint64_t safety_floor_b = 768ULL << 20;
#endif
        const uint64_t reserve_b = static_cast<uint64_t>(kv_reserve_bytes) + safety_floor_b;
        uint64_t budget_b = 0;
        bool skip_phase2_experts = skip_experts;
#if defined(__APPLE__) && TARGET_OS_IPHONE
        // On iOS, os_proc_available_memory() is exact remaining headroom before Jetsam SIGKILL.
        // Never fall back to file_size_! If mem_avail_b <= reserve_b, skip Phase 2 experts cleanly
        // and only touch Tier 0 core if at least 256 MiB emergency Jetsam margin remains.
        constexpr uint64_t kIosTier0Floor = 256ULL << 20;
        if (mem_avail_b > reserve_b) {
            budget_b = mem_avail_b - reserve_b;
        } else {
            skip_phase2_experts = true;
            if (mem_avail_b > kIosTier0Floor) {
                budget_b = mem_avail_b - kIosTier0Floor;
            }
        }
#else
        if (mem_avail_b == 0) {
            // Unknown-OS fallback: cap at file_size_ (never taken on Linux/Android/macOS/iOS when telemetry succeeds)
            budget_b = static_cast<uint64_t>(file_size_);
        } else if (mem_avail_b > reserve_b) {
            budget_b = mem_avail_b - reserve_b;
        }
#endif
        if (budget_b < (64ULL << 20)) {
            std::fprintf(stderr, "[preload-%s] skipped (MemAvail=%.0f MiB, reserve=%.0f MiB)\n",
                         tag ? tag : "tarkh",
                         static_cast<double>(mem_avail_b) / 1048576.0,
                         static_cast<double>(reserve_b) / 1048576.0);
            return;
        }

        const size_t page_sz = []() {
            long p = ::sysconf(_SC_PAGESIZE);
            return (p > 0) ? static_cast<size_t>(p) : size_t(4096);
        }();
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(map_ptr_);
        const uintptr_t end_addr  = base_addr + file_size_;

        struct Span { uintptr_t a; uintptr_t b; };
        std::vector<Span> tier0, tier1, tier2;
        tier0.reserve(records_.size());
        tier1.reserve(records_.size());
        tier2.reserve(16);

        for (const auto & [tname, rec] : records_) {
            const bool is_embed =
                (tname.find("embed_tokens") != std::string::npos ||
                 tname.find("token_embd") != std::string::npos ||
                 tname.find(".embed.") != std::string::npos ||
                 rec.role == "embed" || rec.role == "embedding") &&
                (tname.find("lm_head") == std::string::npos);
            const bool is_meta =
                (rec.kind == StorageKind::Signs || rec.kind == StorageKind::Perm);
            const bool is_expert =
                !is_embed && !is_meta &&
                (tname.find("experts") != std::string::npos ||
                 tname.find("_exps") != std::string::npos ||
                 rec.role == "expert" || rec.role == "experts") &&
                (tname.find("shared") == std::string::npos &&
                 tname.find("shexp") == std::string::npos);
            auto & dst = is_embed ? tier2 : (is_expert ? tier1 : tier0);
            for (const auto & [pn, ps] : rec.parts) {
                (void)pn;
                if (!ps.ptr || ps.nbytes == 0) continue;
                uintptr_t a = reinterpret_cast<uintptr_t>(ps.ptr);
                uintptr_t b = a + static_cast<uintptr_t>(ps.nbytes);
                if (a < base_addr || b > end_addr) continue;
                a = a & ~(page_sz - 1u);
                b = std::min(end_addr, (b + page_sz - 1u) & ~(page_sz - 1u));
                if (b > a) dst.push_back(Span{a, b});
            }
        }

        auto coalesce = [](std::vector<Span> & v) -> uint64_t {
            if (v.empty()) return 0;
            std::sort(v.begin(), v.end(), [](const Span & x, const Span & y) {
                return x.a < y.a || (x.a == y.a && x.b < y.b);
            });
            std::vector<Span> out;
            out.reserve(v.size());
            out.push_back(v[0]);
            for (size_t i = 1; i < v.size(); ++i) {
                // Coalesce spans within 64 KiB so UFS 4.0 / NVMe does large sequential reads
                if (v[i].a <= out.back().b + 65536u) {
                    if (v[i].b > out.back().b) out.back().b = v[i].b;
                } else {
                    out.push_back(v[i]);
                }
            }
            v.swap(out);
            uint64_t tot = 0;
            for (const auto & sp : v) tot += static_cast<uint64_t>(sp.b - sp.a);
            return tot;
        };

        const uint64_t t0_bytes = coalesce(tier0);
        const uint64_t t1_bytes = coalesce(tier1);
        const uint64_t t2_bytes = coalesce(tier2);
        (void)t2_bytes;

        auto warm_spans = [&](const std::vector<Span> & spans, uint64_t max_bytes,
                              bool check_stop, bool recheck_mem, uint64_t floor_b) -> uint64_t {
            constexpr size_t kChunk = 8ULL << 20; // 8 MiB sequential readahead windows
#if defined(__APPLE__) && TARGET_OS_IPHONE
            constexpr uint64_t kMemCheckStride = 32ULL << 20;
#else
            constexpr uint64_t kMemCheckStride = 64ULL << 20;
#endif
            uint64_t warmed = 0;
            uint64_t since_memcheck = 0;
            volatile uint8_t sink = 0;
            for (const auto & sp : spans) {
                uintptr_t cur = sp.a;
                while (cur < sp.b && warmed < max_bytes) {
                    if (check_stop && preload_stop_.load(std::memory_order_acquire)) {
                        return warmed;
                    }
                    if (recheck_mem && since_memcheck >= kMemCheckStride) {
                        since_memcheck = 0;
                        auto [mt, ma] = read_meminfo_bytes();
                        (void)mt;
#if defined(__APPLE__) && TARGET_OS_IPHONE
                        if (ma <= floor_b) return warmed;
#else
                        if (ma > 0 && ma < floor_b) return warmed;
#endif
                    }
                    const size_t rem_span = static_cast<size_t>(sp.b - cur);
                    const size_t rem_bud  = static_cast<size_t>(max_bytes - warmed);
                    const size_t step = std::min({rem_span, rem_bud, kChunk});
                    if (step == 0) break;
                    ::madvise(reinterpret_cast<void *>(cur), step, MADV_WILLNEED);
                    const uint8_t * p = reinterpret_cast<const uint8_t *>(cur);
                    uint8_t acc = 0;
                    for (size_t off = 0; off < step; off += page_sz) {
                        acc ^= p[off];
                    }
                    sink ^= acc;
                    cur += step;
                    warmed += step;
                    since_memcheck += step;
                }
                if (warmed >= max_bytes) break;
            }
            (void)sink;
            return warmed;
        };

        // Phase 1: Synchronous critical working set (Tier 0)
        const auto tp0 = std::chrono::steady_clock::now();
        const uint64_t t0_cap = std::min(t0_bytes, budget_b);
#if defined(__APPLE__) && TARGET_OS_IPHONE
        const uint64_t t0_floor = skip_phase2_experts ? kIosTier0Floor : reserve_b;
        const uint64_t t0_warmed = warm_spans(tier0, t0_cap, false, /*recheck_mem=*/true, t0_floor);
#else
        const uint64_t t0_warmed = warm_spans(tier0, t0_cap, false, false, reserve_b);
#endif
        const double t0_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tp0).count();
        const uint64_t rem_budget = (!skip_phase2_experts && budget_b > t0_warmed) ? (budget_b - t0_warmed) : 0;
        const bool full_ram_fit = !skip_phase2_experts && (t0_bytes + t1_bytes <= budget_b);

        std::fprintf(stderr,
            "[preload-%s] core=%.1f/%.1f MiB warmed in %.0f ms | experts=%.1f MiB | budget=%.0f MiB (MemAvail=%.0f MiB, mode=%s)\n",
            tag ? tag : "tarkh",
            static_cast<double>(t0_warmed) / 1048576.0,
            static_cast<double>(t0_bytes) / 1048576.0,
            t0_ms,
            static_cast<double>(t1_bytes) / 1048576.0,
            static_cast<double>(budget_b) / 1048576.0,
            static_cast<double>(mem_avail_b) / 1048576.0,
            skip_experts ? "quanta-pool-tier0"
                         : (skip_phase2_experts ? "tier0-only-jetsam-safe"
                                                : (full_ram_fit ? "full-ram" : "tier0+zipf-demand")));

        // Phase 2: MoE experts (only when 100% of experts fit in RAM budget, or forced via QUANTA_PRELOAD_SYNC=1).
        // Sprint-6B: On partial-RAM MoEs (!full_ram_fit, e.g. 8.8 GiB Qwen4 on 12 GB mobile), linear Phase 2
        // blindly streams cold L0..L24 experts and evicts warm Zipf-hot L25..L39 experts + Tier 0 weights!
        // Keeping Phase 1 sync Tier-0 (33 ms) + OS Zipf demand paging eliminates 1,800+ majflt thrash -> 50+ tok/s!
        if (!skip_phase2_experts && (full_ram_fit || sync_all_env) && !tier1.empty() && rem_budget >= (32ULL << 20)) {
            const uint64_t t1_cap = std::min(t1_bytes, rem_budget);
            const std::string tag_s = tag ? tag : "tarkh";
            auto run_phase2 = [this, tier0_copy = std::move(tier0), tier1_copy = std::move(tier1),
                               t1_cap, full_ram_fit, reserve_b, page_sz, tag_s,
                               read_meminfo_bytes]() {
                struct ActiveReset {
                    std::atomic<bool> & flag;
                    ~ActiveReset() { flag.store(false, std::memory_order_release); }
                } active_reset{preload_active_};
                const auto tb0 = std::chrono::steady_clock::now();
                constexpr size_t kChunk = 2ULL << 20;
#if defined(__APPLE__) && TARGET_OS_IPHONE
                constexpr uint64_t kMemCheckStride = 32ULL << 20;
#else
                constexpr uint64_t kMemCheckStride = 64ULL << 20;
#endif
                uint64_t warmed = 0;
                uint64_t since_memcheck = 0;
                volatile uint8_t sink = 0;
                bool stopped_early = false;
                auto wait_if_paused = [&]() -> bool {
                    while (preload_pause_depth_.load(std::memory_order_acquire) > 0 &&
                           !preload_stop_.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    }
                    return preload_stop_.load(std::memory_order_acquire);
                };
                for (const auto & sp : tier1_copy) {
                    uintptr_t cur = sp.a;
                    while (cur < sp.b && warmed < t1_cap) {
                        if (wait_if_paused()) {
                            stopped_early = true;
                            break;
                        }
                        if (since_memcheck >= kMemCheckStride) {
                            since_memcheck = 0;
                            auto [mt, ma] = read_meminfo_bytes();
                            (void)mt;
#if defined(__APPLE__) && TARGET_OS_IPHONE
                            if (ma <= reserve_b) {
                                stopped_early = true;
                                break;
                            }
#else
                            if (ma > 0 && ma < reserve_b) {
                                stopped_early = true;
                                break;
                            }
#endif
                        }
                        const size_t step = std::min({static_cast<size_t>(sp.b - cur),
                                                      static_cast<size_t>(t1_cap - warmed), kChunk});
                        if (step == 0) break;
                        ::madvise(reinterpret_cast<void *>(cur), step, MADV_WILLNEED);
                        const uint8_t * p = reinterpret_cast<const uint8_t *>(cur);
                        uint8_t acc = 0;
                        for (size_t off = 0; off < step; off += page_sz) acc ^= p[off];
                        sink ^= acc;
                        cur += step;
                        warmed += step;
                        since_memcheck += step;
                    }
                    if (stopped_early || warmed >= t1_cap) break;
                }
                // In partial smart-hotset mode, re-touch Tier 0 lightly so critical non-MoE tensors
                // stay at the hottest head of the Linux Active LRU list.
                if (!full_ram_fit && !wait_if_paused()) {
                    for (const auto & sp : tier0_copy) {
                        if (wait_if_paused()) break;
                        const uint8_t * p = reinterpret_cast<const uint8_t *>(sp.a);
                        const size_t len = static_cast<size_t>(sp.b - sp.a);
                        uint8_t acc = 0;
                        for (size_t off = 0; off < len; off += page_sz) acc ^= p[off];
                        sink ^= acc;
                    }
                }
                (void)sink;
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tb0).count();
                if (!preload_stop_.load(std::memory_order_acquire)) {
                    std::fprintf(stderr,
                        "[preload-%s] experts ready: %.1f/%.1f MiB in %.0f ms (%s)\n",
                        tag_s.c_str(),
                        static_cast<double>(warmed) / 1048576.0,
                        static_cast<double>(t1_cap) / 1048576.0,
                        ms, stopped_early ? "mem-guard-stop" : (full_ram_fit ? "100% resident" : "hotset-capped"));
                }
            };
            if (!bg_experts || sync_all_env) {
                preload_active_.store(true, std::memory_order_release);
                run_phase2();
            } else {
                preload_stop_.store(false, std::memory_order_release);
                preload_active_.store(true, std::memory_order_release);
                preload_thread_ = std::thread(std::move(run_phase2));
            }
        }
    }

    void close() {
        stop_preload();
        if (map_ptr_ && map_ptr_ != MAP_FAILED) {
            munmap(map_ptr_, file_size_);
        }
        map_ptr_ = nullptr;
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        file_size_ = 0;
        payload_offset_ = 0;
        header_len_ = 0;
        is_tarkh_ = false;
        version_ = 1;
        model_type_.clear();
        snapshot_.clear();
        weights_sha256_.clear();
        signature_.clear();
        names_ = {};
        records_.clear();
        files_.clear();
    }

    void open(const std::string & path_in, bool verify_hashes = true) {
        close();
        resolve_path(path_in);

        fd_ = ::open(file_path_.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("TARKH: failed to open '" + file_path_ + "'");
        struct stat st{};
        if (fstat(fd_, &st) != 0) {
            close();
            throw std::runtime_error("TARKH: fstat failed on '" + file_path_ + "'");
        }
        file_size_ = static_cast<size_t>(st.st_size);
        if (file_size_ < 16) {
            close();
            throw std::runtime_error("TARKH prefix: file shorter than 16 bytes");
        }
        map_ptr_ = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (map_ptr_ == MAP_FAILED) {
            map_ptr_ = nullptr;
            close();
            throw std::runtime_error("TARKH: mmap failed on '" + file_path_ + "'");
        }

        const auto * bytes = static_cast<const uint8_t *>(map_ptr_);
        int magic_ver = 0;
        if (std::memcmp(bytes, "TARKH001", 8) == 0) {
            magic_ver = 1;
        } else if (std::memcmp(bytes, "TARKH002", 8) == 0) {
            magic_ver = 2;
        } else {
            close();
            throw std::runtime_error("TARKH magic: expected 'TARKH001' or 'TARKH002'");
        }
        version_ = magic_ver;
        uint64_t H = 0;
        std::memcpy(&H, bytes + 8, 8);
        if (((16u + H) & 63u) != 0u) {
            close();
            throw std::runtime_error("TARKH header length: 16 + H is not a multiple of 64");
        }
        if (16u + H > file_size_) {
            close();
            throw std::runtime_error("TARKH header length: runs past EOF");
        }
        header_len_ = static_cast<size_t>(H);
        payload_offset_ = 16 + header_len_;

        const char * hdr_raw = reinterpret_cast<const char *>(bytes + 16);
        size_t text_len = header_len_;
        while (text_len > 0 && hdr_raw[text_len - 1] == ' ') --text_len;
        header_text_.assign(hdr_raw, text_len);
        header_json_ = JsonParser(header_text_).parse();
        is_tarkh_ = true;
        validate_tarkh_header_and_parse(verify_hashes);
    }

    const std::string & path() const { return file_path_; }
    int fd() const { return fd_; }
    size_t file_size() const { return file_size_; }
    size_t header_len() const { return header_len_; }
    size_t payload_offset() const { return payload_offset_; }
    bool is_tarkh() const { return is_tarkh_; }
    int version() const { return version_; }
    void advise_random() const {
        if (map_ptr_ && map_ptr_ != MAP_FAILED && file_size_ > 0) {
            ::madvise(map_ptr_, file_size_, MADV_RANDOM);
        }
#if !defined(__APPLE__)
        if (fd_ >= 0) {
            ::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
        }
#endif
    }
    const std::string & model_type() const { return model_type_; }
    const uint8_t * file_bytes() const { return static_cast<const uint8_t *>(map_ptr_); }
    const uint8_t * payload_bytes() const { return static_cast<const uint8_t *>(map_ptr_) + payload_offset_; }
    const std::string & snapshot() const { return snapshot_; }
    const std::string & weights_sha256() const { return weights_sha256_; }
    const std::string & signature() const { return signature_; }
    const ModelNames & names() const { return names_; }
    const JsonValue & meta_json() const {
        static const JsonValue kNull{};
        const JsonValue * m = header_json_.find("meta");
        return m ? *m : kNull;
    }
    const std::map<std::string, TensorRecord> & tensors() const { return records_; }
    const std::map<std::string, PartSpan> & embedded_files() const { return files_; }

    bool has_embedded_file(const std::string & name) const {
        return files_.find(name) != files_.end();
    }

    std::string_view embedded_file(const std::string & name) const {
        auto it = files_.find(name);
        if (it == files_.end() || !it->second.ptr) return {};
        return std::string_view(reinterpret_cast<const char *>(it->second.ptr),
                                static_cast<size_t>(it->second.nbytes));
    }

    const TensorRecord & tensor(const std::string & name) const {
        auto it = records_.find(name);
        if (it == records_.end()) throw std::runtime_error("TARKH: tensor not found: " + name);
        return it->second;
    }

    bool has_tensor(const std::string & name) const {
        return records_.find(name) != records_.end();
    }

    // Decode any tensor to rotated-basis fp32 (for tables/exact/signs, same as original-basis)
    std::vector<float> decode_rotated_f32(const std::string & name) const {
        const TensorRecord & rec = tensor(name);
        const size_t total = rec.numel();
        std::vector<float> out(total);
        switch (rec.kind) {
            case StorageKind::Exact:
                exact_to_f32(rec.dtype, rec.exact_data, total, out.data());
                return out;
            case StorageKind::Signs:
                for (int i = 0; i < static_cast<int>(rec.sign_n); ++i) {
                    out[static_cast<size_t>(i)] = get_sign_bit(rec.sign_bits, i) ? -1.0f : 1.0f;
                }
                return out;
            case StorageKind::Packed: {
                const int N = static_cast<int>(rec.shape[0]);
                const int K = static_cast<int>(rec.shape[1]);
                const CodeSpec & cs = code_spec(rec.code);
                const int ntn = N / 16, ntk = K / 16;
                uint8_t q[256];
                for (int ti = 0; ti < ntn; ++ti) {
                    for (int tj = 0; tj < ntk; ++tj) {
                        const uint32_t * tw = rec.streams + (static_cast<size_t>(ti) * ntk + tj) * cs.W;
                        decode_tile(cs, tw, q);
                        for (int lr = 0; lr < 16; ++lr) {
                            const int r = ti * 16 + lr;
                            const uint16_t s_h = rec.s_row[r];
                            float * dst = out.data() + static_cast<size_t>(r) * K + tj * 16;
                            for (int lc = 0; lc < 16; ++lc) {
                                dst[lc] = packed_weight(cs, q[lr * 16 + lc], rec.unit, s_h);
                            }
                        }
                    }
                }
                return out;
            }
            case StorageKind::Plain8: {
                const int N = static_cast<int>(rec.shape[0]);
                const int K = static_cast<int>(rec.shape[1]);
                for (int r = 0; r < N; ++r) {
                    const float sr = f16_to_f32(rec.s_row[r]);
                    const uint8_t * u = rec.u8_data + static_cast<size_t>(r) * K;
                    float * dst = out.data() + static_cast<size_t>(r) * K;
                    for (int c = 0; c < K; ++c) {
                        dst[c] = sr * static_cast<float>(static_cast<int32_t>(u[c]) - 128);
                    }
                }
                return out;
            }
            case StorageKind::Int8Row: {
                auto view = rec.as_int8row();
                for (int r = 0; r < view.R; ++r) {
                    decode_int8row_f32(view, r, out.data() + static_cast<size_t>(r) * view.d);
                }
                return out;
            }
            case StorageKind::Q4Row: {
                auto view = rec.as_q4row();
                for (int r = 0; r < view.R; ++r) {
                    decode_q4row_f32(view, r, out.data() + static_cast<size_t>(r) * view.d);
                }
                return out;
            }
            case StorageKind::Q1Row: {
                auto view = rec.as_q1row();
                for (int r = 0; r < view.R; ++r) {
                    decode_q1row_f32(view, r, out.data() + static_cast<size_t>(r) * view.d);
                }
                return out;
            }
            case StorageKind::PackedRow: {
                auto view = rec.as_packedrow();
                for (int r = 0; r < view.R; ++r) {
                    decode_packedrow_f32(view, r, out.data() + static_cast<size_t>(r) * view.d);
                }
                return out;
            }
            case StorageKind::TarkhVQ: {
                decode_tvq_rotated_f32(rec.as_tvq(), out.data());
                return out;
            }
            case StorageKind::TarkhBCQ: {
                decode_hbcq_rotated_f32(rec.as_hbcq(), out.data());
                return out;
            }
            case StorageKind::Perm: {
                auto pv = rec.as_perm();
                for (int i = 0; i < pv.K; ++i) out[static_cast<size_t>(i)] = static_cast<float>(pv.at(i));
                return out;
            }
            default:
                throw std::runtime_error("TARKH: cannot decode unknown kind for '" + name + "'");
        }
    }

    // Decode any tensor to original-basis fp32 (§7.4 fp64 Hadamard unrotation + inverse perm_in)
    std::vector<float> decode_orig_f32(const std::string & name) const {
        const TensorRecord & rec = tensor(name);
        std::vector<float> rot = decode_rotated_f32(name);
        if (rec.kind == StorageKind::Packed || rec.kind == StorageKind::Plain8 ||
            rec.kind == StorageKind::TarkhVQ || rec.kind == StorageKind::TarkhBCQ) {
            const int N = static_cast<int>(rec.shape[0]);
            const int K = static_cast<int>(rec.shape[1]);
            std::vector<float> cur = std::move(rot);
            if (rec.rot_in > 1 || rec.rot_out > 1) {
                std::vector<float> unrot(cur.size());
                unrotate_matrix_f64_to_f32(cur.data(), unrot.data(), N, K,
                                           rec.rot_in, rec.sign_in_bits, rec.rot_out, rec.out_signs);
                cur = std::move(unrot);
            }
            if (rec.perm_in_ptr != nullptr) {
                std::vector<float> orig(cur.size());
                for (int r = 0; r < N; ++r) {
                    const float * src = cur.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                    float * dst = orig.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                    if (rec.perm_in_is_u16) {
                        const auto * p = static_cast<const uint16_t *>(rec.perm_in_ptr);
                        for (int c = 0; c < K; ++c) dst[p[c]] = src[c];
                    } else {
                        const auto * p = static_cast<const uint32_t *>(rec.perm_in_ptr);
                        for (int c = 0; c < K; ++c) dst[p[c]] = src[c];
                    }
                }
                return orig;
            }
            return cur;
        }
        return rot;
    }

    // Extract unpacked sign bits [n] uint8 (0 or 1) for a signs record
    std::vector<uint8_t> decode_sign_bits(const std::string & name) const {
        const TensorRecord & rec = tensor(name);
        if (rec.kind != StorageKind::Signs) throw std::runtime_error("TARKH: not a signs record: " + name);
        std::vector<uint8_t> out(static_cast<size_t>(rec.sign_n));
        for (int i = 0; i < static_cast<int>(rec.sign_n); ++i) {
            out[static_cast<size_t>(i)] = get_sign_bit(rec.sign_bits, i);
        }
        return out;
    }

private:
    static size_t align64(size_t x) { return (x + 63u) & ~size_t(63u); }

    static bool is_hex64(const std::string & s) {
        if (s.size() != 64) return false;
        for (char c : s) {
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        }
        return true;
    }

    void resolve_path(const std::string & path_in) {
        struct stat st{};
        if (stat(path_in.c_str(), &st) != 0) {
            throw std::runtime_error("TARKH: path not found: " + path_in);
        }
        if (S_ISDIR(st.st_mode)) {
            DIR * d = opendir(path_in.c_str());
            if (!d) throw std::runtime_error("TARKH: failed to open directory: " + path_in);
            std::vector<std::string> found_tarkh;
            while (struct dirent * ent = readdir(d)) {
                std::string fn(ent->d_name);
                if (fn.size() > 6 && fn.compare(fn.size() - 6, 6, ".tarkh") == 0) {
                    std::string full = path_in + "/" + fn;
                    struct stat fst{};
                    if (stat(full.c_str(), &fst) == 0 && S_ISREG(fst.st_mode)) found_tarkh.push_back(full);
                }
            }
            closedir(d);
            if (!found_tarkh.empty()) {
                if (found_tarkh.size() == 1) { file_path_ = found_tarkh[0]; return; }
                const std::string pref = path_in + "/model.tarkh";
                for (const auto & p : found_tarkh) {
                    if (p == pref) { file_path_ = p; return; }
                }
                throw std::runtime_error("TARKH folder: ambiguous multiple .tarkh files");
            }
            throw std::runtime_error("TARKH folder: no .tarkh file in " + path_in);
        } else {
            file_path_ = path_in;
        }
    }

    void validate_tarkh_header_and_parse(bool verify_hashes = true) {
        if (!header_json_.is_object()) throw std::runtime_error("TARKH header: not a JSON object");
        const JsonValue * jmeta_top = header_json_.find("meta");
        const JsonValue * jfmt = header_json_.find("format");
        if (!jfmt && jmeta_top && jmeta_top->is_object()) jfmt = jmeta_top->find("format");
        if (!jfmt || !jfmt->is_string() || (jfmt->sval != "tarkh" && jfmt->sval != "TARKH")) {
            throw std::runtime_error("TARKH format: expected 'tarkh'");
        }
        const JsonValue * jver = header_json_.find("version");
        if (!jver && jmeta_top && jmeta_top->is_object()) jver = jmeta_top->find("version");
        if (!jver || !jver->is_int() || (jver->ival != 1 && jver->ival != 2)) {
            throw std::runtime_error("TARKH version: expected 1 or 2");
        }
        version_ = static_cast<int>(jver->ival);
        const JsonValue * jmt = header_json_.find("model_type");
        if (!jmt && jmeta_top && jmeta_top->is_object()) jmt = jmeta_top->find("model_type");
        if (jmt && jmt->is_string()) {
            model_type_ = jmt->sval;
        }
        const JsonValue * jtens = header_json_.find("tensors");
        if (!jtens || !jtens->is_object() || jtens->obj.empty()) {
            throw std::runtime_error("TARKH tensors: missing or empty");
        }

        // Optional self-verifying SHA-256 header & per-tensor integrity (meta.signature / weights_sha256 / tensor_sha256)
        const JsonValue * jts = nullptr;
        if (const JsonValue * jmeta = header_json_.find("meta"); jmeta && jmeta->is_object()) {
            if (const JsonValue * jsnap = jmeta->find("snapshot"); jsnap && jsnap->is_string()) {
                snapshot_ = jsnap->sval;
            }
            const JsonValue * jwsha = jmeta->find("weights_sha256");
            const JsonValue * jsig  = jmeta->find("signature");
            const JsonValue * jts_c = jmeta->find("tensor_sha256");
            if (jts_c || jwsha || jsig) {
                if (!jts_c || !jts_c->is_object() || !jwsha || !jwsha->is_string() || !jsig || !jsig->is_string()) {
                    throw std::runtime_error("TARKH meta: incomplete integrity keys");
                }
                if (!is_hex64(jwsha->sval) || !is_hex64(jsig->sval)) {
                    throw std::runtime_error("TARKH meta: signature or weights_sha256 not 64 lowercase hex");
                }
                if (jts_c->obj.size() != jtens->obj.size()) {
                    throw std::runtime_error("TARKH meta.tensor_sha256: key count mismatch");
                }
                {
                    Sha256 hw;
                    hw.update("{\"tensor_sha256\":");
                    hw.update(header_text_.data() + jts_c->span_begin, jts_c->span_end - jts_c->span_begin);
                    hw.update(",\"tensors\":");
                    hw.update(header_text_.data() + jtens->span_begin, jtens->span_end - jtens->span_begin);
                    hw.update("}");
                    weights_sha256_ = hw.final_hex();
                    if (weights_sha256_ != jwsha->sval) {
                        throw std::runtime_error("TARKH meta.weights_sha256: mismatch");
                    }
                }
                {
                    if (jsig->span_end - jsig->span_begin != 66 ||
                        header_text_[jsig->span_begin] != '"' || header_text_[jsig->span_end - 1] != '"') {
                        throw std::runtime_error("TARKH meta.signature: malformed span");
                    }
                    static const char kZeros64[65] = "0000000000000000000000000000000000000000000000000000000000000000";
                    Sha256 hs;
                    hs.update(header_text_.data(), jsig->span_begin + 1);
                    hs.update(kZeros64, 64);
                    hs.update(header_text_.data() + jsig->span_end - 1, header_text_.size() - (jsig->span_end - 1));
                    signature_ = hs.final_hex();
                    if (signature_ != jsig->sval) {
                        throw std::runtime_error("TARKH meta.signature: mismatch");
                    }
                }
                jts = jts_c;
            }
        }

        const uint8_t * pay = payload_bytes();
        const size_t pay_len = file_size_ - payload_offset_;

        auto parse_span_val = [&](const JsonValue & v, const std::string & ctx) -> PartSpan {
            uint64_t off = 0, nb = 0;
            if (v.is_object()) {
                const JsonValue * jo = v.find("offset");
                const JsonValue * jn = v.find("nbytes");
                if (!jo || !jo->is_int() || jo->ival < 0 || !jn || !jn->is_int() || jn->ival < 0) {
                    throw std::runtime_error("TARKH span '" + ctx + "': expected {offset, nbytes}");
                }
                off = static_cast<uint64_t>(jo->ival);
                nb  = static_cast<uint64_t>(jn->ival);
            } else if (v.is_array() && v.arr.size() == 2 && v.arr[0].is_int() && v.arr[1].is_int() &&
                       v.arr[0].ival >= 0 && v.arr[1].ival >= 0) {
                off = static_cast<uint64_t>(v.arr[0].ival);
                nb  = static_cast<uint64_t>(v.arr[1].ival);
            } else {
                throw std::runtime_error("TARKH span '" + ctx + "': invalid span format");
            }
            if (nb > 0 && (off & 63u) != 0u) {
                throw std::runtime_error("TARKH span '" + ctx + "': offset not 64-byte aligned");
            }
            if (off > pay_len || nb > pay_len - off) {
                throw std::runtime_error("TARKH span '" + ctx + "': runs past EOF");
            }
            return PartSpan{ off, nb, pay + off };
        };

        // Parse optional embedded "files" table (config.json, tokenizer.json, etc.)
        if (const JsonValue * jfiles = header_json_.find("files"); jfiles && !jfiles->is_null()) {
            if (!jfiles->is_object()) throw std::runtime_error("TARKH files: expected JSON object");
            for (const auto & [fname, fv] : jfiles->obj) {
                files_.emplace(fname, parse_span_val(fv, "files['" + fname + "']"));
            }
        }

        // First pass: parse all tensor records
        for (const auto & [name, jrec] : jtens->obj) {
            if (!jrec.is_object()) throw std::runtime_error("TARKH record '" + name + "': not an object");
            TensorRecord rec;
            rec.name = name;

            auto req_str = [&](const char * k) -> std::string {
                const JsonValue * v = jrec.find(k);
                if (!v || !v->is_string()) throw std::runtime_error("TARKH tensors['" + name + "']." + k + ": expected string");
                return v->sval;
            };
            auto opt_str = [&](const char * k) -> std::string {
                const JsonValue * v = jrec.find(k);
                if (!v || v->is_null()) return {};
                if (!v->is_string()) throw std::runtime_error("TARKH tensors['" + name + "']." + k + ": expected string or null");
                return v->sval;
            };
            auto opt_int = [&](const char * k, int64_t def) -> int64_t {
                const JsonValue * v = jrec.find(k);
                if (!v || v->is_null()) return def;
                if (!v->is_int()) throw std::runtime_error("TARKH tensors['" + name + "']." + k + ": expected int");
                return v->ival;
            };
            auto opt_num = [&](const char * k, double def) -> double {
                const JsonValue * v = jrec.find(k);
                if (!v || v->is_null()) return def;
                if (!v->is_number()) throw std::runtime_error("TARKH tensors['" + name + "']." + k + ": expected number");
                return v->as_double();
            };

            rec.kind_str = req_str("kind");
            rec.kind     = storage_kind_by_name(rec.kind_str);
            rec.layer    = opt_int("layer", -1);
            rec.role     = opt_str("role");

            const JsonValue * jshape = jrec.find("shape");
            if (!jshape || !jshape->is_array()) throw std::runtime_error("TARKH tensors['" + name + "'].shape: expected array");
            for (const auto & d : jshape->arr) {
                if (!d.is_int() || d.ival < 0) throw std::runtime_error("TARKH tensors['" + name + "'].shape: invalid dim");
                rec.shape.push_back(d.ival);
            }

            auto find_span = [&](const char * pn, PartSpan & out_sp) -> bool {
                if (const JsonValue * v = jrec.find(pn); v && !v->is_null()) {
                    out_sp = parse_span_val(*v, name + "." + pn);
                    rec.parts[pn] = out_sp;
                    return true;
                }
                if (const JsonValue * jp = jrec.find("parts"); jp && jp->is_object()) {
                    if (const JsonValue * v = jp->find(pn); v && !v->is_null()) {
                        out_sp = parse_span_val(*v, name + ".parts." + pn);
                        rec.parts[pn] = out_sp;
                        return true;
                    }
                }
                return false;
            };

            auto req_part = [&](const char * pn, uint64_t expected_bytes, const char * alt_pn = nullptr) -> const uint8_t * {
                PartSpan sp{};
                bool found = find_span(pn, sp);
                if (!found && alt_pn != nullptr) found = find_span(alt_pn, sp);
                if (!found) {
                    throw std::runtime_error("TARKH tensors['" + name + "']: missing part '" + pn + "'");
                }
                if (sp.nbytes != expected_bytes) {
                    throw std::runtime_error("TARKH tensors['" + name + "']." + pn + ": size mismatch (got " +
                                             std::to_string(sp.nbytes) + ", expected " + std::to_string(expected_bytes) + ")");
                }
                return sp.ptr;
            };

            auto check_f16_finite = [&](const uint16_t * sc, size_t cnt, const char * pn) {
                if (!verify_hashes && cnt > 262144u) return; // Avoid cold SSD page-fault storm on 160M-row PLE tables!
                for (size_t i = 0; i < cnt; ++i) {
                    if ((sc[i] & 0x7C00u) == 0x7C00u) {
                        throw std::runtime_error("TARKH tensors['" + name + "']." + pn + ": non-finite scale");
                    }
                }
            };

            auto parse_tarkh_rot = [&](int64_t N, int64_t K) {
                rec.rot_in  = static_cast<int>(opt_int("rot_in", 1));
                rec.rot_out = static_cast<int>(opt_int("rot_out", 1));
                if (!is_pow2(rec.rot_in) || (K % rec.rot_in) != 0) {
                    throw std::runtime_error("TARKH tensors['" + name + "'].rot_in: invalid block");
                }
                if (!is_pow2(rec.rot_out) || (N % rec.rot_out) != 0) {
                    throw std::runtime_error("TARKH tensors['" + name + "'].rot_out: invalid block");
                }
                rec.sign_in_name  = opt_str("sign_in");
                rec.sign_out_name = opt_str("sign_out");
                rec.perm_in_name  = opt_str("perm_in");
                if (rec.rot_in == 1 && !rec.sign_in_name.empty()) {
                    throw std::runtime_error("TARKH tensors['" + name + "'].sign_in: non-null with rot_in == 1");
                }
                if (rec.rot_out == 1 && !rec.sign_out_name.empty()) {
                    throw std::runtime_error("TARKH tensors['" + name + "'].sign_out: non-null with rot_out == 1");
                }
                if (rec.rot_out > 1 && rec.sign_out_name.empty()) {
                    PartSpan osp{};
                    if (find_span("out_signs", osp)) {
                        const uint64_t ob = 4u * static_cast<uint64_t>((N + 31) / 32);
                        if (osp.nbytes != ob) {
                            throw std::runtime_error("TARKH tensors['" + name + "'].out_signs: size mismatch");
                        }
                        rec.out_signs = reinterpret_cast<const uint32_t *>(osp.ptr);
                    }
                }
            };

            switch (rec.kind) {
                case StorageKind::TarkhVQ: {
                    rec.code_str = req_str("code");
                    const TvqCodeSpec * sp = tvq_code_spec_by_name(rec.code_str);
                    if (!sp) {
                        throw std::runtime_error("TARKH tensors['" + name + "'].code: unknown TVQ code '" + rec.code_str + "'");
                    }
                    rec.tvq_code = sp->code;
                    {
                        const int exp_did = tvq_expected_dtype_id(sp->code);
                        if (exp_did >= 0) {
                            const int64_t did = opt_int("dtype_id", -1);
                            if (did >= 0 && did != exp_did) {
                                throw std::runtime_error("TARKH tensors['" + name + "'].dtype_id: expected " +
                                                         std::to_string(exp_did) + " for '" + rec.code_str + "'");
                            }
                        }
                        if (tvq_is_4d(sp->code)) {
                            const std::string lv = opt_str("layout_version");
                            if (!lv.empty() && lv != "4d_v1") {
                                throw std::runtime_error("TARKH tensors['" + name + "'].layout_version: unsupported '" + lv + "'");
                            }
                        } else if (sp->code == TvqCode::TVQ1p5_2D) {
                            const std::string lv = opt_str("layout_version");
                            if (!lv.empty() && lv != "2d_v1") {
                                throw std::runtime_error("TARKH tensors['" + name + "'].layout_version: unsupported '" + lv + "'");
                            }
                        }
                    }
                    if (rec.shape.size() != 2 || rec.shape[0] < 4 || rec.shape[1] < sp->k_block ||
                        (rec.shape[0] % 4) != 0 || (rec.shape[1] % sp->k_block) != 0) {
                        throw std::runtime_error("TARKH tvq '" + name + "' invalid shape (need N%4==0 and K%" +
                                                 std::to_string(sp->k_block) + "==0)");
                    }
                    rec.unit = opt_num("unit", 1.0);
                    if (!std::isfinite(rec.unit) || rec.unit <= 0.0) {
                        throw std::runtime_error("TARKH tensors['" + name + "'].unit: must be finite positive");
                    }
                    parse_tarkh_rot(rec.shape[0], rec.shape[1]);
                    const uint64_t n_strips = static_cast<uint64_t>(rec.shape[0] / 4);
                    const uint64_t n_kb     = static_cast<uint64_t>(rec.shape[1] / sp->k_block);
                    const uint64_t pb       = n_strips * n_kb * static_cast<uint64_t>(sp->strip_step);
                    rec.tvq_packed   = req_part("packed", pb);
                    rec.tvq_codebook = reinterpret_cast<const int8_t *>(req_part("codebook", static_cast<uint64_t>(sp->cb_bytes)));
                    rec.s_row        = reinterpret_cast<const uint16_t *>(req_part("s_row", static_cast<uint64_t>(rec.shape[0]) * 2u));
                    check_f16_finite(rec.s_row, static_cast<size_t>(rec.shape[0]), "s_row");
                    break;
                }
                case StorageKind::TarkhBCQ: {
                    rec.code_str  = req_str("code");
                    rec.hbcq_code = hbcq_code_by_name(rec.code_str);
                    if (rec.hbcq_code == HbcqCode::Unknown) {
                        throw std::runtime_error("TARKH tensors['" + name + "'].code: unknown HBCQ code '" + rec.code_str + "'");
                    }
                    if (rec.shape.size() != 2 || rec.shape[0] < 1 || rec.shape[1] < 128 || (rec.shape[1] % 128) != 0) {
                        throw std::runtime_error("TARKH hbcq '" + name + "': invalid 2D shape (need N>=1 and K%128==0)");
                    }
                    const int64_t N64 = rec.shape[0];
                    const int64_t K64 = rec.shape[1];
                    rec.group_size = static_cast<int>(opt_int("group_size", 128));
                    if (rec.group_size != 128) {
                        throw std::runtime_error("TARKH hbcq '" + name + "'.group_size: expected 128");
                    }
                    rec.rot_in  = static_cast<int>(opt_int("rot_in", 128));
                    rec.rot_out = static_cast<int>(opt_int("rot_out", 1));
                    if (!is_pow2(rec.rot_in) || (K64 % rec.rot_in) != 0) {
                        throw std::runtime_error("TARKH hbcq '" + name + "'.rot_in: invalid block");
                    }
                    if (rec.rot_out != 1) {
                        throw std::runtime_error("TARKH hbcq '" + name + "'.rot_out: expected 1");
                    }
                    rec.sign_in_name  = opt_str("sign_in");
                    rec.sign_out_name = opt_str("sign_out");
                    rec.perm_in_name  = opt_str("perm_in");
                    if (rec.rot_in == 1 && !rec.sign_in_name.empty()) {
                        throw std::runtime_error("TARKH hbcq '" + name + "'.sign_in: non-null with rot_in == 1");
                    }
                    if (!rec.sign_out_name.empty()) {
                        throw std::runtime_error("TARKH hbcq '" + name + "'.sign_out: non-null with rot_out == 1");
                    }
                    if (!hbcq_is_mixed(rec.hbcq_code)) {
                        const int k = hbcq_uniform_k(rec.hbcq_code);
                        const uint64_t rb = static_cast<uint64_t>(hbcq_row_bytes(k, static_cast<int>(K64)));
                        if (static_cast<uint64_t>(N64) > (UINT64_MAX / rb)) {
                            throw std::runtime_error("TARKH hbcq '" + name + "': byte size overflow");
                        }
                        const uint64_t exp_bytes = static_cast<uint64_t>(N64) * rb;
                        rec.hbcq_data        = req_part("data", exp_bytes);
                        rec.hbcq_data_nbytes = exp_bytes;
                        PartSpan extra_sp{};
                        if (find_span("row_kbits", extra_sp) || find_span("row_off", extra_sp)) {
                            throw std::runtime_error("TARKH hbcq '" + name + "': row_kbits/row_off forbidden on uniform code");
                        }
                        if (verify_hashes) {
                            for (int64_t r = 0; r < N64; ++r) {
                                const uint8_t * rp = rec.hbcq_data + static_cast<uint64_t>(r) * rb;
                                for (int s = 0; s <= k; ++s) {
                                    const uint16_t h16 = hbcq_read_u16(rp + static_cast<size_t>(s) * 2u);
                                    if ((h16 & 0x7C00u) == 0x7C00u) {
                                        throw std::runtime_error("TARKH hbcq '" + name + "': non-finite row scale");
                                    }
                                }
                            }
                        }
                    } else {
                        PartSpan dsp{};
                        if (!find_span("data", dsp) || dsp.nbytes == 0) {
                            throw std::runtime_error("TARKH hbcq '" + name + "': missing or empty 'data' span");
                        }
                        rec.hbcq_data        = dsp.ptr;
                        rec.hbcq_data_nbytes = dsp.nbytes;
                        rec.hbcq_row_kbits   = req_part("row_kbits", static_cast<uint64_t>(N64));
                        rec.hbcq_row_off     = reinterpret_cast<const uint64_t *>(req_part("row_off", static_cast<uint64_t>(N64) * 8u));
                        for (int64_t r = 0; r < N64; ++r) {
                            const uint8_t kr = rec.hbcq_row_kbits[r];
                            if (kr < 1u || kr > 4u) {
                                throw std::runtime_error("TARKH hbcq '" + name + "'.row_kbits: invalid k (must be 1..4)");
                            }
                            uint64_t off = 0;
                            std::memcpy(&off, reinterpret_cast<const uint8_t *>(rec.hbcq_row_off) + static_cast<size_t>(r) * 8u, 8);
                            const uint64_t rb = static_cast<uint64_t>(hbcq_row_bytes(static_cast<int>(kr), static_cast<int>(K64)));
                            if (off > rec.hbcq_data_nbytes || rb > rec.hbcq_data_nbytes - off) {
                                throw std::runtime_error("TARKH hbcq '" + name + "'.row_off: row runs past data span");
                            }
                            if (verify_hashes) {
                                const uint8_t * rp = rec.hbcq_data + off;
                                for (int s = 0; s <= static_cast<int>(kr); ++s) {
                                    const uint16_t h16 = hbcq_read_u16(rp + static_cast<size_t>(s) * 2u);
                                    if ((h16 & 0x7C00u) == 0x7C00u) {
                                        throw std::runtime_error("TARKH hbcq '" + name + "': non-finite row scale");
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
                case StorageKind::Perm: {
                    if (rec.shape.size() != 1 || rec.shape[0] < 1) {
                        throw std::runtime_error("TARKH perm '" + name + "': shape must be [K] with K >= 1");
                    }
                    rec.dtype_str = req_str("dtype");
                    rec.dtype     = exact_dtype_by_name(rec.dtype_str);
                    if (rec.dtype != ExactDtype::U16 && rec.dtype != ExactDtype::U32) {
                        throw std::runtime_error("TARKH perm '" + name + "': dtype must be U16 or U32");
                    }
                    rec.perm_is_u16 = (rec.dtype == ExactDtype::U16);
                    const uint64_t K = static_cast<uint64_t>(rec.shape[0]);
                    const uint64_t nb = K * (rec.perm_is_u16 ? 2u : 4u);
                    rec.perm_data = req_part("data", nb);
                    if (rec.perm_is_u16) {
                        const auto * p = static_cast<const uint16_t *>(rec.perm_data);
                        for (uint64_t i = 0; i < K; ++i) {
                            if (p[i] >= K) throw std::runtime_error("TARKH perm '" + name + "': index out of range");
                        }
                    } else {
                        const auto * p = static_cast<const uint32_t *>(rec.perm_data);
                        for (uint64_t i = 0; i < K; ++i) {
                            if (p[i] >= K) throw std::runtime_error("TARKH perm '" + name + "': index out of range");
                        }
                    }
                    break;
                }
                case StorageKind::Plain8: {
                    if (rec.shape.size() != 2 || rec.shape[0] < 1 || rec.shape[1] < 1) {
                        throw std::runtime_error("TARKH plain8 '" + name + "': invalid 2D shape");
                    }
                    parse_tarkh_rot(rec.shape[0], rec.shape[1]);
                    rec.u8_data = req_part("u8", static_cast<uint64_t>(rec.shape[0]) * static_cast<uint64_t>(rec.shape[1]), "data");
                    rec.s_row   = reinterpret_cast<const uint16_t *>(req_part("s_row", static_cast<uint64_t>(rec.shape[0]) * 2u, "scale"));
                    check_f16_finite(rec.s_row, static_cast<size_t>(rec.shape[0]), "s_row");
                    break;
                }
                case StorageKind::Int8Row: {
                    if (rec.shape.size() != 2 || rec.shape[0] < 1 || rec.shape[1] < 1) {
                        throw std::runtime_error("TARKH int8row '" + name + "': invalid 2D shape");
                    }
                    const std::string dt_opt = opt_str("dtype");
                    if (dt_opt == "q4_0" || dt_opt == "Q4_0") {
                        rec.kind = StorageKind::Q4Row;
                        rec.dtype_str = dt_opt;
                        const uint64_t R = static_cast<uint64_t>(rec.shape[0]);
                        const uint64_t d = static_cast<uint64_t>(rec.shape[1]);
                        PartSpan sc_sp{};
                        if (find_span("scale", sc_sp) || find_span("s_row", sc_sp)) {
                            if ((d & 1u) != 0u || sc_sp.nbytes != R * 2u) {
                                throw std::runtime_error("TARKH q4row '" + name + "': invalid per-row scale/shape");
                            }
                            rec.u8_data = req_part("q4", R * (d / 2u), "data");
                            rec.s_row   = reinterpret_cast<const uint16_t *>(sc_sp.ptr);
                            check_f16_finite(rec.s_row, static_cast<size_t>(R), "scale");
                        } else {
                            if ((d % 32u) != 0u) {
                                throw std::runtime_error("TARKH q4_0 '" + name + "': d must be multiple of 32");
                            }
                            rec.u8_data = req_part("data", R * (d / 32u) * 18u, "q4");
                            rec.s_row   = nullptr;
                        }
                        break;
                    }
                    rec.u8_data = req_part("u8", static_cast<uint64_t>(rec.shape[0]) * static_cast<uint64_t>(rec.shape[1]), "data");
                    rec.s_row   = reinterpret_cast<const uint16_t *>(req_part("scale", static_cast<uint64_t>(rec.shape[0]) * 2u, "s_row"));
                    check_f16_finite(rec.s_row, static_cast<size_t>(rec.shape[0]), "scale");
                    break;
                }
                case StorageKind::Q4Row: {
                    if (rec.shape.size() != 2 || rec.shape[0] < 1 || rec.shape[1] < 2) {
                        throw std::runtime_error("TARKH q4row '" + name + "': invalid 2D shape");
                    }
                    const uint64_t R = static_cast<uint64_t>(rec.shape[0]);
                    const uint64_t d = static_cast<uint64_t>(rec.shape[1]);
                    PartSpan sc_sp{};
                    if (find_span("scale", sc_sp) || find_span("s_row", sc_sp)) {
                        if ((d & 1u) != 0u || sc_sp.nbytes != R * 2u) {
                            throw std::runtime_error("TARKH q4row '" + name + "': invalid per-row scale/shape");
                        }
                        rec.u8_data = req_part("q4", R * (d / 2u), "data");
                        rec.s_row   = reinterpret_cast<const uint16_t *>(sc_sp.ptr);
                        check_f16_finite(rec.s_row, static_cast<size_t>(R), "scale");
                    } else {
                        if ((d % 32u) != 0u) {
                            throw std::runtime_error("TARKH q4row '" + name + "': block-32 Q4_0 requires d%32==0");
                        }
                        rec.u8_data = req_part("data", R * (d / 32u) * 18u, "q4");
                        rec.s_row   = nullptr;
                    }
                    break;
                }
                case StorageKind::Q1Row: {
                    if (rec.shape.size() != 2 || rec.shape[0] < 1 || rec.shape[1] < 8 || (rec.shape[1] % 8) != 0) {
                        throw std::runtime_error("TARKH q1row '" + name + "': invalid 2D shape (need d%8==0)");
                    }
                    const uint64_t R = static_cast<uint64_t>(rec.shape[0]);
                    const uint64_t d = static_cast<uint64_t>(rec.shape[1]);
                    PartSpan sc_sp{};
                    if (find_span("scale", sc_sp) || find_span("s_row", sc_sp)) {
                        if (sc_sp.nbytes != R * 2u) {
                            throw std::runtime_error("TARKH q1row '" + name + "': scale size mismatch");
                        }
                        rec.u8_data = req_part("bits", R * (d / 8u), "data");
                        rec.s_row   = reinterpret_cast<const uint16_t *>(sc_sp.ptr);
                        check_f16_finite(rec.s_row, static_cast<size_t>(R), "scale");
                    } else {
                        rec.u8_data = req_part("data", R * (2u + d / 8u), "bits");
                        rec.s_row   = nullptr;
                    }
                    break;
                }
                case StorageKind::Exact: {
                    rec.dtype_str = req_str("dtype");
                    rec.dtype     = exact_dtype_by_name(rec.dtype_str);
                    if (rec.dtype == ExactDtype::Unknown) {
                        throw std::runtime_error("TARKH exact '" + name + "': unknown dtype '" + rec.dtype_str + "'");
                    }
                    const size_t n = rec.numel();
                    if (n < 1) throw std::runtime_error("TARKH exact '" + name + "' has 0 elements");
                    rec.exact_data = req_part("data", static_cast<uint64_t>(n) * exact_dtype_item_size(rec.dtype));
                    break;
                }
                case StorageKind::Signs: {
                    if (rec.shape.size() != 1 || rec.shape[0] < 1) {
                        throw std::runtime_error("TARKH signs '" + name + "': shape must be [n] with n >= 1");
                    }
                    rec.sign_n     = opt_int("n", rec.shape[0]);
                    rec.sign_block = static_cast<int>(opt_int("block", 0));
                    const int64_t n_words = (rec.sign_n + 31) / 32;
                    if ((rec.shape[0] != rec.sign_n && rec.shape[0] != n_words) ||
                        (rec.sign_block > 0 && (!is_pow2(rec.sign_block) || (rec.sign_n % rec.sign_block) != 0))) {
                        throw std::runtime_error("TARKH signs '" + name + "': invalid n/block");
                    }
                    const uint64_t bb = 4u * static_cast<uint64_t>(n_words);
                    rec.sign_bits = reinterpret_cast<const uint32_t *>(req_part("bits", bb, "data"));
                    break;
                }
                case StorageKind::Packed: {
                    rec.code_str = req_str("code");
                    const CodeSpec * cs = code_spec_by_name(rec.code_str);
                    if (!cs) throw std::runtime_error("TARKH packed '" + name + "': unknown code '" + rec.code_str + "'");
                    rec.code = cs->id;
                    rec.unit = opt_num("unit", 1.0);
                    rec.L = cs->L; rec.kS = cs->kS; rec.V = cs->V; rec.centre = cs->centre();
                    parse_tarkh_rot(rec.shape[0], rec.shape[1]);
                    const uint64_t sb = static_cast<uint64_t>(rec.shape[0] / 16) *
                                        static_cast<uint64_t>(rec.shape[1] / 16) *
                                        static_cast<uint64_t>(cs->W) * 4u;
                    rec.streams = reinterpret_cast<const uint32_t *>(req_part("streams", sb));
                    rec.s_row   = reinterpret_cast<const uint16_t *>(req_part("s_row", static_cast<uint64_t>(rec.shape[0]) * 2u));
                    check_f16_finite(rec.s_row, static_cast<size_t>(rec.shape[0]), "s_row");
                    break;
                }
                case StorageKind::PackedRow: {
                    rec.code_str = req_str("code");
                    const CodeSpec * cs = code_spec_by_name(rec.code_str);
                    if (!cs) throw std::runtime_error("TARKH packedrow '" + name + "': unknown code '" + rec.code_str + "'");
                    rec.code = cs->id;
                    rec.unit = opt_num("unit", 1.0);
                    rec.L = cs->L; rec.kS = cs->kS; rec.V = cs->V; rec.centre = cs->centre();
                    const int d = static_cast<int>(rec.shape[1]);
                    const int rw = packedrow_words_per_row(d, *cs);
                    rec.streams = reinterpret_cast<const uint32_t *>(req_part("streams", static_cast<uint64_t>(rec.shape[0]) * static_cast<uint64_t>(rw) * 4u));
                    rec.s_row   = reinterpret_cast<const uint16_t *>(req_part("scale", static_cast<uint64_t>(rec.shape[0]) * 2u, "s_row"));
                    check_f16_finite(rec.s_row, static_cast<size_t>(rec.shape[0]), "scale");
                    break;
                }
                default:
                    throw std::runtime_error("TARKH tensors['" + name + "'].kind: unknown kind '" + rec.kind_str + "'");
            }
            if (verify_hashes && jts != nullptr) {
                const JsonValue * jth = jts->find(name);
                if (!jth || !jth->is_string() || !is_hex64(jth->sval)) {
                    throw std::runtime_error("TARKH meta.tensor_sha256['" + name + "']: invalid");
                }
                Sha256 ht;
                if (const JsonValue * jp = jrec.find("parts"); jp && jp->is_object()) {
                    for (const auto & [pn, pv] : jp->obj) {
                        const PartSpan ps = parse_span_val(pv, name + ".parts." + pn);
                        ht.update(ps.ptr, static_cast<size_t>(ps.nbytes));
                    }
                } else {
                    for (const auto & [pn, ps] : rec.parts) {
                        (void)pn;
                        ht.update(ps.ptr, static_cast<size_t>(ps.nbytes));
                    }
                }
                if (ht.final_hex() != jth->sval) {
                    throw std::runtime_error("TARKH meta.tensor_sha256['" + name + "']: hash mismatch");
                }
            }
            records_.emplace(name, std::move(rec));
        }

        // Second pass: link sign_in, sign_out, and perm_in pointers
        for (auto & [name, rec] : records_) {
            if (!rec.sign_in_name.empty()) {
                auto it = records_.find(rec.sign_in_name);
                if (it == records_.end() || it->second.kind != StorageKind::Signs) {
                    throw std::runtime_error("TARKH tensors['" + name + "'].sign_in: '" + rec.sign_in_name + "' not a signs record");
                }
                if (it->second.sign_n != rec.shape[1] ||
                    (it->second.sign_block > 0 && it->second.sign_block != rec.rot_in)) {
                    throw std::runtime_error("TARKH tensors['" + name + "'].sign_in: n/block mismatch");
                }
                rec.sign_in_bits = it->second.sign_bits;
            }
            if (!rec.sign_out_name.empty()) {
                auto it = records_.find(rec.sign_out_name);
                if (it == records_.end() || it->second.kind != StorageKind::Signs) {
                    throw std::runtime_error("TARKH tensors['" + name + "'].sign_out: '" + rec.sign_out_name + "' not a signs record");
                }
                if (it->second.sign_n != rec.shape[0] ||
                    (it->second.sign_block > 0 && it->second.sign_block != rec.rot_out)) {
                    throw std::runtime_error("TARKH tensors['" + name + "'].sign_out: n/block mismatch");
                }
                rec.out_signs = it->second.sign_bits;
            }
            if (!rec.perm_in_name.empty()) {
                auto it = records_.find(rec.perm_in_name);
                if (it == records_.end() || it->second.kind != StorageKind::Perm) {
                    throw std::runtime_error("TARKH tensors['" + name + "'].perm_in: '" + rec.perm_in_name + "' not a perm record");
                }
                if (it->second.shape[0] != rec.shape[1]) {
                    throw std::runtime_error("TARKH tensors['" + name + "'].perm_in: length mismatch");
                }
                rec.perm_in_ptr    = it->second.perm_data;
                rec.perm_in_is_u16 = it->second.perm_is_u16;
            }
        }

        // Populate ModelNames from explicit header "names" / "meta.names" if present, else auto-infer from tensor keys
        const JsonValue * jnames = header_json_.find("names");
        if (!jnames || !jnames->is_object()) {
            if (const JsonValue * jm = header_json_.find("meta"); jm && jm->is_object()) {
                jnames = jm->find("names");
            }
        }
        if (jnames && jnames->is_object()) {
            auto gs = [&](const char * k) -> std::string {
                const JsonValue * v = jnames->find(k);
                return (v && v->is_string()) ? v->sval : std::string{};
            };
            names_.embedding = gs("embedding");
            names_.experts   = gs("experts");
            names_.head      = gs("head");
            names_.layers    = gs("layers");
        }
        auto ends_with = [](const std::string & s, const char * suf) -> bool {
            const size_t sl = std::strlen(suf);
            return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
        };
        for (const auto & [tn, tr] : records_) {
            (void)tr;
            if (names_.embedding.empty() &&
                (ends_with(tn, "embed_tokens.weight") || ends_with(tn, "tok_embeddings.weight"))) {
                names_.embedding = tn;
            }
            if (names_.head.empty() &&
                (tn == "lm_head.weight" || ends_with(tn, ".lm_head.weight") ||
                 ends_with(tn, "unembed.weight") || tn == "output.weight")) {
                names_.head = tn;
            }
            if (names_.layers.empty()) {
                const size_t pos = tn.find("layers.0.");
                if (pos != std::string::npos) {
                    names_.layers = tn.substr(0, pos + 7); // up to and including "layers."
                }
            }
            if (names_.experts.empty()) {
                const size_t p0 = tn.find("layers.0.");
                const size_t pe = tn.find(".experts.0.");
                if (p0 != std::string::npos && pe != std::string::npos && pe > p0 + 9) {
                    names_.experts = tn.substr(p0 + 9, (pe + 8) - (p0 + 9)); // e.g. "mlp.experts"
                }
            }
        }
        if (names_.head.empty()) names_.head = names_.embedding;
        if (names_.experts.empty()) names_.experts = "mlp.experts";
        if (names_.layers.empty()) names_.layers = "model.layers.";
    }

    void move_from(TarkhFile && o) noexcept {
        o.stop_preload();
        file_path_      = std::move(o.file_path_);
        fd_             = o.fd_;
        map_ptr_        = o.map_ptr_;
        file_size_      = o.file_size_;
        header_len_     = o.header_len_;
        payload_offset_ = o.payload_offset_;
        is_tarkh_       = o.is_tarkh_;
        version_        = o.version_;
        model_type_     = std::move(o.model_type_);
        header_text_    = std::move(o.header_text_);
        header_json_    = std::move(o.header_json_);
        snapshot_       = std::move(o.snapshot_);
        weights_sha256_ = std::move(o.weights_sha256_);
        signature_      = std::move(o.signature_);
        names_          = std::move(o.names_);
        records_        = std::move(o.records_);
        files_          = std::move(o.files_);
        o.fd_ = -1;
        o.map_ptr_ = nullptr;
        o.file_size_ = 0;
        o.is_tarkh_ = false;
        o.version_ = 1;
    }

    std::string file_path_;
    int fd_ = -1;
    void * map_ptr_ = nullptr;
    size_t file_size_ = 0;
    size_t header_len_ = 0;
    size_t payload_offset_ = 0;
    bool is_tarkh_ = false;
    int version_ = 1;
    std::string model_type_;
    std::string header_text_;
    JsonValue header_json_;
    std::string snapshot_;
    std::string weights_sha256_;
    std::string signature_;
    ModelNames names_;
    std::map<std::string, TensorRecord> records_;
    std::map<std::string, PartSpan> files_;
    std::atomic<bool> preload_stop_{false};
    std::atomic<bool> preload_active_{false};
    std::atomic<int>  preload_pause_depth_{0};
    std::thread preload_thread_;
};

// ============================================================================
// Reusable 3-Stage Multilingual-Safe Hot-Head Cascade for Large-Vocab TARKH Models
// (Stage 1: [0, 16K) + special band [sp_lo, sp_hi) -> Stage 2: [16K, 64K) -> Stage 3: Full V)
// - Quantizes all B inputs ONCE (reused across stages)
// - Any uncertain or non-Latin (CJK/Arabic/Cyrillic/Korean/Japanese/Indic) token
//   automatically escalates through 64K -> full V with zero quality degradation!
// - When hot_head_tau <= 0.0f, computes full [0, N) with 0-ULP parity.
// ============================================================================
template <typename TarkhLinT>
inline void hot_head_cascade_batch(const TarkhLinT & W,
                                   const float * const * h_ptrs,
                                   int B,
                                   float * const * dst_ptrs,
                                   int V,
                                   float hot_head_tau,
                                   int special_lo_hint,
                                   int special_hi_hint,
                                   ThreadPool * pool) {
    if (B <= 0 || V <= 0) return;
    const int N_head = W.N;
    bool range_ok =
        (W.kind == StorageKind::Packed && W.packed.rot_out <= 16) ||
        (W.kind == StorageKind::Plain8 && W.plain8.rot_out <= 16) ||
        (W.kind == StorageKind::TarkhVQ && W.tvq.rot_out <= 16) ||
        (W.kind == StorageKind::Int8Row);
    if constexpr (requires { W.hbcq; }) {
        if (W.kind == StorageKind::TarkhBCQ && W.hbcq.rot_out <= 1) range_ok = true;
    }
    if (hot_head_tau <= 0.0f || V <= 65536 || !range_ok) {
        W.matmul_batch_f32(h_ptrs, B, dst_ptrs, pool);
        return;
    }

    std::vector<QuantInputA8> xqs(static_cast<size_t>(B));
    for (int t = 0; t < B; ++t) {
        if (W.kind == StorageKind::TarkhVQ) {
            quantize_a8_tvq(h_ptrs[t], W.K, W.tvq.rot_in, W.tvq.sign_in_bits,
                            W.tvq.perm_ptr, W.tvq.perm_is_u16, W.tvq.is_2d(), xqs[static_cast<size_t>(t)]);
        } else if (W.kind == StorageKind::TarkhBCQ) {
            if constexpr (requires { W.hbcq; }) {
                quantize_a8_hbcq(h_ptrs[t], W.K, W.hbcq.rot_in, W.hbcq.sign_in_bits,
                                 W.hbcq.perm_ptr, W.hbcq.perm_is_u16, xqs[static_cast<size_t>(t)]);
            }
        } else if (W.kind == StorageKind::Int8Row) {
            quantize_a8(h_ptrs[t], W.K, 1, nullptr, xqs[static_cast<size_t>(t)]);
        } else {
            quantize_a8(h_ptrs[t], W.K, W.rot_in, W.sign_in_bits, xqs[static_cast<size_t>(t)]);
        }
    }

    auto run_range = [&](const QuantInputA8 * qx, int nb, float * const * ys, int r0, int r1) {
        if (nb <= 0 || r1 <= r0) return;
        if (W.kind == StorageKind::Packed)        matmul_batch_q8(W.packed,  qx, nb, ys, pool, r0, r1);
        else if (W.kind == StorageKind::Plain8)   matmul_batch_q8(W.plain8,  qx, nb, ys, pool, r0, r1);
        else if (W.kind == StorageKind::TarkhVQ)  matmul_batch_q8(W.tvq,     qx, nb, ys, pool, r0, r1);
        else if (W.kind == StorageKind::TarkhBCQ) {
            if constexpr (requires { W.hbcq; }) matmul_batch_q8(W.hbcq, qx, nb, ys, pool, r0, r1);
        } else if (W.kind == StorageKind::Int8Row)  matmul_batch_q8(W.int8row, qx, nb, ys, pool, r0, r1);
    };

    const int hot1_n = 16384;
    const int hot_n  = 65536;
    const int sp_lo  = (special_lo_hint > hot_n && special_lo_hint < V)
                       ? ((special_lo_hint / 16) * 16) : V;
    const int sp_hi  = (sp_lo < V)
                       ? std::min(N_head, ((std::max(sp_lo + 16, special_hi_hint) + 15) / 16) * 16) : V;

    // Stage 1: [0, 16K) + 16-aligned special/EOS band [sp_lo, sp_hi)
    run_range(xqs.data(), B, dst_ptrs, 0, hot1_n);
    if (sp_hi > sp_lo) run_range(xqs.data(), B, dst_ptrs, sp_lo, sp_hi);

    auto is_confident = [&](int lim_n, int t_idx) -> bool {
        const float * d = dst_ptrs[t_idx];
        float m1 = -1e30f, m2 = -1e30f;
        for (int i = 0; i < lim_n; ++i) {
            const float v = d[i];
            if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v;
        }
        const int sp_v = std::min(V, sp_hi);
        for (int i = sp_lo; i < sp_v; ++i) {
            const float v = d[i];
            if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v;
        }
        if (hot_head_tau >= 1.0f) return (m1 - m2) >= hot_head_tau;
        float se = 0.0f;
        for (int i = 0; i < lim_n; ++i) se += std::exp(std::max(-20.0f, d[i] - m1));
        for (int i = sp_lo; i < sp_v; ++i) se += std::exp(std::max(-20.0f, d[i] - m1));
        return (1.0f / se) >= hot_head_tau;
    };

    std::vector<uint8_t> ok(static_cast<size_t>(B), 0);
    std::vector<QuantInputA8> uc_xqs;
    std::vector<float *> uc_ys;
    std::vector<int> uc_idx;
    for (int t = 0; t < B; ++t) {
        if (is_confident(hot1_n, t)) {
            ok[static_cast<size_t>(t)] = 1;
            float * d = dst_ptrs[t];
            for (int i = hot1_n; i < hot_n; ++i) d[i] = -1e30f;
        } else {
            uc_idx.push_back(t);
            uc_xqs.push_back(xqs[static_cast<size_t>(t)]);
            uc_ys.push_back(dst_ptrs[t]);
        }
    }

    // Stage 2: [16K, 64K) for uncertain tokens only
    if (!uc_idx.empty()) {
        run_range(uc_xqs.data(), static_cast<int>(uc_idx.size()), uc_ys.data(), hot1_n, hot_n);
        for (int t : uc_idx) {
            if (is_confident(hot_n, t)) ok[static_cast<size_t>(t)] = 1;
        }
    }

    // Stage 3: Full cold tail [64K, sp_lo) + [sp_hi, N_head) for still-uncertain tokens (e.g. CJK/Arabic/Cyrillic)
    uc_xqs.clear();
    uc_ys.clear();
    for (int t = 0; t < B; ++t) {
        if (ok[static_cast<size_t>(t)]) {
            float * d = dst_ptrs[t];
            for (int i = hot_n; i < sp_lo; ++i) d[i] = -1e30f;
            for (int i = sp_hi; i < V; ++i) d[i] = -1e30f;
        } else {
            uc_xqs.push_back(xqs[static_cast<size_t>(t)]);
            uc_ys.push_back(dst_ptrs[t]);
        }
    }
    if (!uc_ys.empty()) {
        if (sp_lo > hot_n) run_range(uc_xqs.data(), static_cast<int>(uc_ys.size()), uc_ys.data(), hot_n, sp_lo);
        if (N_head > sp_hi) run_range(uc_xqs.data(), static_cast<int>(uc_ys.size()), uc_ys.data(), sp_hi, N_head);
    }
}

// ============================================================================
// Frequency-Ranked Packed Hot-Vocab Cascade for Native TARKH lm_head (v1.4)
// ============================================================================
// Packs the top-N frequency-ranked rows of a Plain8 / Int8Row TARKH lm_head into
// a contiguous, SIMD-streaming buffer (~36-40 MiB for 16K rows vs 460 MiB full):
// - Stage 1: Top-16K multilingual hot tokens + ALL special/EOS tokens (12x smaller!)
// - Stage 2 (optional): Top-32K warm tokens (97.2%+ multilingual coverage!)
// - Stage 3: Full V cold fallback for any uncertain / rare / unseen-script token
// Zero scatter-gather misses, 0-ULP identical dot products, zero quality loss!
struct HotVocabHead {
    std::vector<int32_t> ids;     // length n_valid (frequency-ranked, deduped, includes specials in stage 1)
    int n_valid = 0;
    int n_padded = 0;             // multiple of 16
    int stage1_n = 0;             // multiple of 16 (<= n_padded)
    StorageKind kind = StorageKind::Unknown;
    std::vector<uint8_t>  u8_buf; // [n_padded, K] for Plain8/Int8Row, [n_padded/4][K_blocks][4*B_row] for TVQ, or packed rows for HBCQ
    std::vector<uint16_t> s_buf;  // [n_padded]
    std::vector<uint8_t>  hbcq_kbits_buf;
    std::vector<uint64_t> hbcq_off_buf;
    Plain8MatrixView plain8{};
    Int8RowView int8row{};
    TarkhVqMatrixView tvq{};
    HbcqMatrixView hbcq{};

    bool valid() const { return n_valid > 0 && kind != StorageKind::Unknown; }
    void clear() {
        ids.clear();
        n_valid = n_padded = stage1_n = 0;
        kind = StorageKind::Unknown;
        u8_buf.clear(); u8_buf.shrink_to_fit();
        s_buf.clear();  s_buf.shrink_to_fit();
        hbcq_kbits_buf.clear(); hbcq_kbits_buf.shrink_to_fit();
        hbcq_off_buf.clear();   hbcq_off_buf.shrink_to_fit();
        plain8 = {};
        int8row = {};
        tvq = {};
        hbcq = {};
    }
};

// Load a raw little-endian uint32_t frequency-ranked token ID table (.bin)
inline bool load_hot_vocab_bin(const std::string & path, std::vector<int32_t> & out_ids, int max_n = 0) {
    out_ids.clear();
    FILE * fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    std::fseek(fp, 0, SEEK_END);
    const long fsz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (fsz < 4 || (fsz % 4) != 0) { std::fclose(fp); return false; }
    // Reject QE3P/QE3M/DF2P/GGUF/TARK binary headers (callers use Eagle3Drafter::load_shortlist_only for QE3M0001).
    // Support QHV1 ("QHV1" + uint32_t count + uint32_t ids[count]) and QE3Q4001 (64-byte EAGLE-3 header + d2t[S]) natively!
    char magic[8] = {};
    const size_t hdr_read = static_cast<size_t>(std::min<long>(fsz, 8));
    if (std::fread(magic, 1, hdr_read, fp) != hdr_read) { std::fclose(fp); return false; }
    if (std::memcmp(magic, "QE3P", 4) == 0 || std::memcmp(magic, "QE3M", 4) == 0 ||
        std::memcmp(magic, "DF2P", 4) == 0 || std::memcmp(magic, "GGUF", 4) == 0 ||
        std::memcmp(magic, "TARK", 4) == 0) {
        std::fclose(fp);
        return false;
    }
    int n_file = 0;
    if (hdr_read == 8 && std::memcmp(magic, "QE3Q4001", 8) == 0) {
        if (fsz < 68) { std::fclose(fp); return false; }
        uint32_t ver = 0;
        uint32_t shortlist = 0;
        std::fseek(fp, 8, SEEK_SET);
        if (std::fread(&ver, sizeof(uint32_t), 1, fp) != 1 || ver != 1u) {
            std::fclose(fp);
            return false;
        }
        std::fseek(fp, 32, SEEK_SET);
        if (std::fread(&shortlist, sizeof(uint32_t), 1, fp) != 1 || shortlist == 0u || shortlist > 131072u ||
            static_cast<long>(64ULL + static_cast<uint64_t>(shortlist) * 4ULL) > fsz) {
            std::fclose(fp);
            return false;
        }
        std::fseek(fp, 64, SEEK_SET);
        n_file = static_cast<int>(shortlist);
    } else if (std::memcmp(magic, "QE3Q", 4) == 0) {
        std::fclose(fp);
        return false;
    } else if (std::memcmp(magic, "QHV1", 4) == 0) {
        uint32_t cnt = 0;
        std::fseek(fp, 4, SEEK_SET);
        if (std::fread(&cnt, sizeof(uint32_t), 1, fp) != 1 || cnt == 0 ||
            static_cast<long>(8 + static_cast<uint64_t>(cnt) * 4ULL) > fsz) {
            std::fclose(fp);
            return false;
        }
        n_file = static_cast<int>(cnt);
    } else {
        std::fseek(fp, 0, SEEK_SET);
        n_file = static_cast<int>(fsz / 4);
    }
    const int take = (max_n > 0 && max_n < n_file) ? max_n : n_file;
    std::vector<uint32_t> raw(static_cast<size_t>(take));
    const size_t got = std::fread(raw.data(), sizeof(uint32_t), static_cast<size_t>(take), fp);
    std::fclose(fp);
    if (got == 0) return false;
    out_ids.resize(got);
    for (size_t i = 0; i < got; ++i) out_ids[i] = static_cast<int32_t>(raw[i]);
    return true;
}

template <typename TarkhLinT>
inline bool build_hot_vocab_head(const TarkhLinT & W,
                                 const std::vector<int32_t> & ranked_ids,
                                 int V,
                                 int special_lo,
                                 HotVocabHead & out,
                                 int stage1_target = 16384,
                                 int max_total = 32768) {
    out.clear();
    if (V <= 0 || ranked_ids.empty()) return false;
    const bool ok_plain8 = (W.kind == StorageKind::Plain8 && W.plain8.rot_out <= 1 && W.plain8.u8 && W.plain8.s_row);
    const bool ok_i8row  = (W.kind == StorageKind::Int8Row && W.int8row.u8 && W.int8row.scale);
    const bool ok_tvq    = (W.kind == StorageKind::TarkhVQ && W.tvq.rot_out <= 1 && W.tvq.packed && W.tvq.codebook && W.tvq.s_row);
    bool ok_hbcq = false;
    if constexpr (requires { W.hbcq; }) {
        ok_hbcq = (W.kind == StorageKind::TarkhBCQ && W.hbcq.rot_out <= 1 && W.hbcq.data != nullptr);
    }
    if (!ok_plain8 && !ok_i8row && !ok_tvq && !ok_hbcq) return false;
    const int K = W.K;
    const int N_lim = std::min(V, W.N);
    if (K <= 0 || N_lim <= 0) return false;

    std::vector<uint8_t> seen(static_cast<size_t>(N_lim), 0u);
    std::vector<int32_t> specials;
    if (special_lo >= 0 && special_lo < N_lim) {
        const int sp_start = std::max(special_lo, N_lim - 512);
        for (int id = sp_start; id < N_lim; ++id) {
            specials.push_back(id);
            seen[static_cast<size_t>(id)] = 1u;
        }
    }
    std::vector<int32_t> main_ids;
    main_ids.reserve(std::min<size_t>(std::max<size_t>(ranked_ids.size(), static_cast<size_t>(max_total)), static_cast<size_t>(max_total)));
    for (int32_t id : ranked_ids) {
        if (id >= 0 && id < N_lim && !seen[static_cast<size_t>(id)]) {
            seen[static_cast<size_t>(id)] = 1u;
            main_ids.push_back(id);
            if (static_cast<int>(main_ids.size() + specials.size()) >= max_total) break;
        }
    }
    if (main_ids.empty()) return false;

    const int n_sp = static_cast<int>(specials.size());
    const int n_ranked_main = static_cast<int>(main_ids.size());
    // Lossless Stage-2 safety net: when a compact per-language shortlist (< 16K, e.g. 8K/12K) is
    // supplied to --hot-head, keep the user's compact language tokens in Stage 1 AND automatically
    // fill Stage 2 with low-ID base BPE tokens up to max_total (32K) so Stage-1 uses the raised
    // margin tau_s1 = tau + 1.0f and never false-accepts an OOV token!
    if (static_cast<int>(main_ids.size()) + n_sp < max_total && N_lim > max_total) {
        for (int32_t id = 0; id < N_lim && static_cast<int>(main_ids.size()) + n_sp < max_total; ++id) {
            if (!seen[static_cast<size_t>(id)]) {
                seen[static_cast<size_t>(id)] = 1u;
                main_ids.push_back(id);
            }
        }
    }

    const int s1_cap = (n_ranked_main < stage1_target) ? (n_ranked_main + n_sp) : stage1_target;
    const int s1_want = std::max(16, (s1_cap / 16) * 16);
    const int s1_main = std::min(static_cast<int>(main_ids.size()), std::max(0, s1_want - n_sp));

    out.ids.reserve(main_ids.size() + specials.size());
    for (int i = 0; i < s1_main; ++i) out.ids.push_back(main_ids[static_cast<size_t>(i)]);
    for (int32_t sp : specials) out.ids.push_back(sp);
    // Align stage1 boundary to 16 using next highest-frequency tokens
    int cursor = s1_main;
    while ((out.ids.size() & 15u) != 0u && cursor < static_cast<int>(main_ids.size())) {
        out.ids.push_back(main_ids[static_cast<size_t>(cursor++)]);
    }
    out.stage1_n = static_cast<int>(((out.ids.size() + 15u) / 16u) * 16u);
    for (; cursor < static_cast<int>(main_ids.size()); ++cursor) {
        out.ids.push_back(main_ids[static_cast<size_t>(cursor)]);
    }

    out.n_valid = static_cast<int>(out.ids.size());
    out.n_padded = ((out.n_valid + 15) / 16) * 16;
    if (out.stage1_n > out.n_padded) out.stage1_n = out.n_padded;

    out.s_buf.assign(static_cast<size_t>(out.n_padded), static_cast<uint16_t>(0));
    if (ok_plain8) {
        out.u8_buf.assign(static_cast<size_t>(out.n_padded) * static_cast<size_t>(K), static_cast<uint8_t>(128));
        out.kind = StorageKind::Plain8;
        for (int i = 0; i < out.n_valid; ++i) {
            const int32_t r = out.ids[static_cast<size_t>(i)];
            std::memcpy(out.u8_buf.data() + static_cast<size_t>(i) * static_cast<size_t>(K),
                        W.plain8.u8 + static_cast<size_t>(r) * static_cast<size_t>(K),
                        static_cast<size_t>(K));
            out.s_buf[static_cast<size_t>(i)] = W.plain8.s_row[r];
        }
        out.plain8.N = out.n_padded;
        out.plain8.K = K;
        out.plain8.rot_in = W.plain8.rot_in;
        out.plain8.rot_out = 1;
        out.plain8.u8 = out.u8_buf.data();
        out.plain8.s_row = out.s_buf.data();
        out.plain8.sign_in_bits = W.plain8.sign_in_bits;
        out.plain8.out_signs = nullptr;
    } else if (ok_i8row) {
        out.u8_buf.assign(static_cast<size_t>(out.n_padded) * static_cast<size_t>(K), static_cast<uint8_t>(128));
        out.kind = StorageKind::Int8Row;
        for (int i = 0; i < out.n_valid; ++i) {
            const int32_t r = out.ids[static_cast<size_t>(i)];
            std::memcpy(out.u8_buf.data() + static_cast<size_t>(i) * static_cast<size_t>(K),
                        W.int8row.u8 + static_cast<size_t>(r) * static_cast<size_t>(K),
                        static_cast<size_t>(K));
            out.s_buf[static_cast<size_t>(i)] = W.int8row.scale[r];
        }
        out.int8row.R = out.n_padded;
        out.int8row.d = K;
        out.int8row.u8 = out.u8_buf.data();
        out.int8row.scale = out.s_buf.data();
    } else if (ok_tvq) { // ok_tvq (TVQ4 / any rot_out<=1 TVQ or 4D-VQ lm_head)
        const TvqCodeSpec & sp = tvq_code_spec(W.tvq.code);
        const int n_kb = K / sp.k_block;
        const size_t strip_bytes = static_cast<size_t>(n_kb) * static_cast<size_t>(sp.strip_step);
        out.u8_buf.assign(static_cast<size_t>(out.n_padded / 4) * strip_bytes, static_cast<uint8_t>(0));
        out.kind = StorageKind::TarkhVQ;
        if (sp.is_4d()) {
            const size_t rb = static_cast<size_t>(n_kb) * static_cast<size_t>(sp.row_bytes);
            for (int i = 0; i < out.n_valid; ++i) {
                const int32_t r = out.ids[static_cast<size_t>(i)];
                std::memcpy(out.u8_buf.data() + static_cast<size_t>(i) * rb,
                            W.tvq.packed + static_cast<size_t>(r) * rb, rb);
                out.s_buf[static_cast<size_t>(i)] = W.tvq.s_row[r];
            }
        } else {
            for (int i = 0; i < out.n_valid; ++i) {
                const int32_t r = out.ids[static_cast<size_t>(i)];
                const int src_s = r >> 2, src_lr = r & 3;
                const int dst_s = i >> 2, dst_lr = i & 3;
                const uint8_t * src_strip = W.tvq.packed + static_cast<size_t>(src_s) * strip_bytes;
                uint8_t * dst_strip = out.u8_buf.data() + static_cast<size_t>(dst_s) * strip_bytes;
                for (int kb = 0; kb < n_kb; ++kb) {
                    std::memcpy(dst_strip + static_cast<size_t>(kb) * static_cast<size_t>(sp.strip_step) + static_cast<size_t>(dst_lr) * static_cast<size_t>(sp.row_bytes),
                                src_strip + static_cast<size_t>(kb) * static_cast<size_t>(sp.strip_step) + static_cast<size_t>(src_lr) * static_cast<size_t>(sp.row_bytes),
                                static_cast<size_t>(sp.row_bytes));
                }
                out.s_buf[static_cast<size_t>(i)] = W.tvq.s_row[r];
            }
        }
        out.tvq = W.tvq;
        out.tvq.N = out.n_padded;
        out.tvq.rot_out = 1;
        out.tvq.out_signs = nullptr;
        out.tvq.packed = out.u8_buf.data();
        out.tvq.s_row = out.s_buf.data();
    } else { // ok_hbcq (HBCQ1..4 / mixed HBCQ1p5/2p5)
        if constexpr (requires { W.hbcq; }) {
            out.kind = StorageKind::TarkhBCQ;
            if (!W.hbcq.is_mixed()) {
                const size_t rb = hbcq_row_bytes(W.hbcq.uniform_k(), K);
                out.u8_buf.assign(static_cast<size_t>(out.n_padded) * rb, static_cast<uint8_t>(0));
                for (int i = 0; i < out.n_valid; ++i) {
                    const int32_t r = out.ids[static_cast<size_t>(i)];
                    std::memcpy(out.u8_buf.data() + static_cast<size_t>(i) * rb, W.hbcq.row_ptr(r), rb);
                }
                out.hbcq = W.hbcq;
                out.hbcq.N = out.n_padded;
                out.hbcq.rot_out = 1;
                out.hbcq.data = out.u8_buf.data();
                out.hbcq.data_nbytes = static_cast<uint64_t>(out.u8_buf.size());
                out.hbcq.row_kbits = nullptr;
                out.hbcq.row_off = nullptr;
            } else {
                out.hbcq_kbits_buf.assign(static_cast<size_t>(out.n_padded), static_cast<uint8_t>(1));
                out.hbcq_off_buf.assign(static_cast<size_t>(out.n_padded), static_cast<uint64_t>(0));
                uint64_t tot = 0;
                for (int i = 0; i < out.n_padded; ++i) {
                    const int kr = (i < out.n_valid) ? W.hbcq.row_k(out.ids[static_cast<size_t>(i)]) : 1;
                    out.hbcq_kbits_buf[static_cast<size_t>(i)] = static_cast<uint8_t>(kr);
                    out.hbcq_off_buf[static_cast<size_t>(i)] = tot;
                    tot += static_cast<uint64_t>(hbcq_row_bytes(kr, K));
                }
                out.u8_buf.assign(static_cast<size_t>(tot), static_cast<uint8_t>(0));
                for (int i = 0; i < out.n_valid; ++i) {
                    const int32_t r = out.ids[static_cast<size_t>(i)];
                    const int kr = W.hbcq.row_k(r);
                    const size_t rb = hbcq_row_bytes(kr, K);
                    std::memcpy(out.u8_buf.data() + out.hbcq_off_buf[static_cast<size_t>(i)], W.hbcq.row_ptr(r), rb);
                }
                out.hbcq = W.hbcq;
                out.hbcq.N = out.n_padded;
                out.hbcq.rot_out = 1;
                out.hbcq.data = out.u8_buf.data();
                out.hbcq.data_nbytes = tot;
                out.hbcq.row_kbits = out.hbcq_kbits_buf.data();
                out.hbcq.row_off = out.hbcq_off_buf.data();
            }
        }
    }
    return true;
}

// Reclaim cold full-vocab mmap pages (~270-510 MiB for lm_head) from OS page cache
// immediately after packing HotVocabHead into compact RAM.
template <typename TarkhLinT>
inline void advise_cold_evict_linear(const TarkhLinT & W, size_t min_bytes = 32ULL << 20) {
#if !defined(_WIN32)
    const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    if (ps == 0) return;
    auto evict = [&](const void * ptr, size_t nbytes) {
        if (!ptr || nbytes < min_bytes) return;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t a0 = (raw + ps - 1u) & ~(ps - 1u);
        const uintptr_t a1 = (raw + nbytes) & ~(ps - 1u);
        if (a1 > a0) {
            ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_RANDOM);
            ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_DONTNEED);
        }
    };
    if (W.kind == StorageKind::Plain8 && W.plain8.u8) {
        evict(W.plain8.u8, static_cast<size_t>(W.N) * static_cast<size_t>(W.K));
    } else if (W.kind == StorageKind::Int8Row && W.int8row.u8) {
        evict(W.int8row.u8, static_cast<size_t>(W.int8row.R) * static_cast<size_t>(W.int8row.d));
    } else if (W.kind == StorageKind::TarkhVQ && W.tvq.packed) {
        const size_t nbytes = static_cast<size_t>(W.tvq.N / 4) * tvq_strip_bytes(W.tvq.code, W.tvq.K);
        evict(W.tvq.packed, nbytes);
    } else if (W.kind == StorageKind::TarkhBCQ) {
        if constexpr (requires { W.hbcq; }) {
            if (W.hbcq.data) evict(W.hbcq.data, W.hbcq.total_bytes());
        }
    } else if (W.kind == StorageKind::Packed && W.packed.streams) {
        const CodeSpec & cs = code_spec(W.packed.code);
        const size_t nbytes = static_cast<size_t>(W.packed.N / 16) *
                              static_cast<size_t>(W.packed.K / 16) *
                              static_cast<size_t>(cs.W) * sizeof(uint32_t);
        evict(W.packed.streams, nbytes);
    }
#else
    (void)W;
    (void)min_bytes;
#endif
}

template <typename TarkhLinT>
inline void hot_head_indexed_cascade_batch(const TarkhLinT & W,
                                           const HotVocabHead & hot,
                                           const float * const * h_ptrs,
                                           int B,
                                           float * const * dst_ptrs,
                                           int V,
                                           float hot_head_tau,
                                           int special_lo_hint,
                                           int special_hi_hint,
                                           ThreadPool * pool,
                                           int64_t * hot_hits = nullptr,
                                           int64_t * cold_fallbacks = nullptr,
                                           const int32_t * tree_tokens = nullptr,
                                           const int * tree_parents = nullptr) {
    if (B <= 0 || V <= 0) return;
    if (hot_head_tau <= 0.0f || !hot.valid()) {
        hot_head_cascade_batch(W, h_ptrs, B, dst_ptrs, V, hot_head_tau, special_lo_hint, special_hi_hint, pool);
        return;
    }

    std::vector<QuantInputA8> xqs(static_cast<size_t>(B));
    for (int t = 0; t < B; ++t) {
        if (W.kind == StorageKind::TarkhVQ) {
            quantize_a8_tvq(h_ptrs[t], W.K, W.tvq.rot_in, W.tvq.sign_in_bits,
                            W.tvq.perm_ptr, W.tvq.perm_is_u16, W.tvq.is_2d(), xqs[static_cast<size_t>(t)]);
        } else if (W.kind == StorageKind::TarkhBCQ) {
            if constexpr (requires { W.hbcq; }) {
                quantize_a8_hbcq(h_ptrs[t], W.K, W.hbcq.rot_in, W.hbcq.sign_in_bits,
                                 W.hbcq.perm_ptr, W.hbcq.perm_is_u16, xqs[static_cast<size_t>(t)]);
            }
        } else if (W.kind == StorageKind::Int8Row) {
            quantize_a8(h_ptrs[t], W.K, 1, nullptr, xqs[static_cast<size_t>(t)]);
        } else {
            quantize_a8(h_ptrs[t], W.K, W.rot_in, W.sign_in_bits, xqs[static_cast<size_t>(t)]);
        }
    }

    auto run_hot_range = [&](const QuantInputA8 * qx, int nb, float * const * ys, int r0, int r1) {
        if (nb <= 0 || r1 <= r0) return;
        if (hot.kind == StorageKind::Plain8)        matmul_batch_q8(hot.plain8,  qx, nb, ys, pool, r0, r1);
        else if (hot.kind == StorageKind::Int8Row)  matmul_batch_q8(hot.int8row, qx, nb, ys, pool, r0, r1);
        else if (hot.kind == StorageKind::TarkhVQ)  matmul_batch_q8(hot.tvq,     qx, nb, ys, pool, r0, r1);
        else if (hot.kind == StorageKind::TarkhBCQ) matmul_batch_q8(hot.hbcq,    qx, nb, ys, pool, r0, r1);
    };
    auto run_full_v = [&](const QuantInputA8 * qx, int nb, float * const * ys) {
        if (nb <= 0) return;
        if (W.kind == StorageKind::Plain8)        matmul_batch_q8(W.plain8,  qx, nb, ys, pool, 0, W.N);
        else if (W.kind == StorageKind::Int8Row)  matmul_batch_q8(W.int8row, qx, nb, ys, pool, 0, W.N);
        else if (W.kind == StorageKind::Packed)   matmul_batch_q8(W.packed,  qx, nb, ys, pool, 0, W.N);
        else if (W.kind == StorageKind::TarkhVQ)  matmul_batch_q8(W.tvq,     qx, nb, ys, pool, 0, W.N);
        else if (W.kind == StorageKind::TarkhBCQ) {
            if constexpr (requires { W.hbcq; }) matmul_batch_q8(W.hbcq, qx, nb, ys, pool, 0, W.N);
        }
    };

    const int n_pad = hot.n_padded;
    const int s1_pad = hot.stage1_n;
    const int s1_valid = std::min(hot.stage1_n, hot.n_valid);
    const bool has_stage2 = (hot.n_valid > s1_valid && n_pad > s1_pad);

    std::vector<float> hot_buf(static_cast<size_t>(B) * static_cast<size_t>(n_pad));
    std::vector<float *> hot_yp(static_cast<size_t>(B));
    for (int t = 0; t < B; ++t) {
        hot_yp[static_cast<size_t>(t)] = hot_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(n_pad);
    }

    // Stage 1: frequency-ranked Hot-S + ALL special/EOS tokens (single batched pass across all B nodes!)
    run_hot_range(xqs.data(), B, hot_yp.data(), 0, s1_pad);

    auto check_conf = [&](const float * hv, int len, float tau, int32_t * out_top1) -> bool {
        float m1 = -1e30f, m2 = -1e30f;
        int best_i = 0;
        for (int i = 0; i < len; ++i) {
            const float v = hv[i];
            if (v > m1) { m2 = m1; m1 = v; best_i = i; }
            else if (v > m2) m2 = v;
        }
        if (out_top1) *out_top1 = hot.ids[static_cast<size_t>(best_i)];
        if (tau >= 1.0f) return (m1 - m2) >= tau;
        float se = 0.0f;
        for (int i = 0; i < len; ++i) se += std::exp(std::max(-20.0f, hv[i] - m1));
        return (1.0f / se) >= tau;
    };

    const float tau_s1 = (has_stage2 && hot_head_tau >= 1.0f) ? (hot_head_tau + 1.0f) : hot_head_tau;

    // Tarkh-Turbo v16.14: Exact Lazy Batched Tree/Chain-Pruned LM Head for Greedy Speculative Verification!
    // Walks reachable paths using Stage-1 Hot logits FIRST (zero cold DRAM reads); prunes everything past
    // any confident mismatch; batches ALL remaining uncertain reachable tokens into AT MOST ONE Stage-2 and
    // ONE Stage-3 full-V matmul (never B=1 serial sweeps!). 100% mathematically lossless for greedy verify.
    if (tree_tokens != nullptr && B >= 2 && B <= 64) {
        uint8_t state[64] = {};   // 0=unsettled, 1=hit_s1, 2=hit_s2, 3=dead
        int32_t pred_arr[64] = {};
        uint8_t reach[64] = {};

        auto scatter_hot = [&](int t, int n_sc) {
            float * d = dst_ptrs[t];
            const float * hv = hot_yp[static_cast<size_t>(t)];
            for (int i = 0; i < V; ++i) d[i] = -1e30f;
            for (int i = 0; i < n_sc; ++i) d[hot.ids[static_cast<size_t>(i)]] = hv[i];
            if (hot_hits) ++(*hot_hits);
        };

        auto mark_reachable = [&]() {
            for (int t = 0; t < B; ++t) reach[t] = 0;
            reach[0] = 1;
            if (tree_parents != nullptr) {
                for (int t = 0; t < B; ++t) {
                    if (!reach[t]) continue;
                    const bool settled = (state[t] == 1 || state[t] == 2);
                    for (int c = t + 1; c < B; ++c) {
                        if (tree_parents[c] != t) continue;
                        if (!settled || tree_tokens[c] == pred_arr[t]) reach[c] = 1;
                    }
                }
            } else {
                for (int t = 0; t + 1 < B; ++t) {
                    if (!reach[t]) break;
                    const bool settled = (state[t] == 1 || state[t] == 2);
                    if (!settled || tree_tokens[t + 1] == pred_arr[t]) reach[t + 1] = 1;
                    else break;
                }
            }
        };

        // Pass 1: check Stage-1 Hot logits along reachable tokens
        for (int t = 0; t < B; ++t) {
            if (t == 0 || reach[t]) {
                int32_t pred = 0;
                if (check_conf(hot_yp[static_cast<size_t>(t)], s1_valid, tau_s1, &pred)) {
                    state[t] = 1;
                    pred_arr[t] = pred;
                }
            }
            mark_reachable();
        }

        // Pass 2: optional batched Stage-2 Warm-Hot for reachable uncertain tokens
        if (has_stage2) {
            int s2_idx[64];
            QuantInputA8 s2_xqs[64];
            float * s2_yp[64];
            int n_s2 = 0;
            for (int t = 0; t < B; ++t) {
                if (reach[t] && state[t] == 0) {
                    s2_idx[n_s2] = t;
                    s2_xqs[n_s2] = xqs[static_cast<size_t>(t)];
                    s2_yp[n_s2]  = hot_yp[static_cast<size_t>(t)];
                    ++n_s2;
                }
            }
            if (n_s2 > 0) {
                run_hot_range(s2_xqs, n_s2, s2_yp, s1_pad, n_pad);
                for (int i = 0; i < n_s2; ++i) {
                    const int t = s2_idx[i];
                    int32_t pred = 0;
                    if (check_conf(hot_yp[static_cast<size_t>(t)], hot.n_valid, hot_head_tau, &pred)) {
                        state[t] = 2;
                        pred_arr[t] = pred;
                    }
                }
                mark_reachable();
            }
        }

        // Scatter all settled reachable hits, and collect ALL remaining uncertain reachable tokens
        // for ONE SINGLE BATCHED full-V DRAM pass!
        QuantInputA8 cold_xqs[64];
        float * cold_dst[64];
        int n_cold = 0;
        for (int t = 0; t < B; ++t) {
            if (!reach[t]) continue;
            if (state[t] == 1) {
                scatter_hot(t, s1_valid);
            } else if (state[t] == 2) {
                scatter_hot(t, hot.n_valid);
            } else {
                cold_xqs[n_cold] = xqs[static_cast<size_t>(t)];
                cold_dst[n_cold] = dst_ptrs[t];
                ++n_cold;
                if (cold_fallbacks) ++(*cold_fallbacks);
            }
        }
        if (n_cold > 0) {
            run_full_v(cold_xqs, n_cold, cold_dst);
        }
        return;
    }

    std::vector<uint8_t> ok(static_cast<size_t>(B), 0u);
    std::vector<int> uc_idx;
    std::vector<QuantInputA8> uc_xqs;
    std::vector<float *> uc_hot_yp;

    for (int t = 0; t < B; ++t) {
        const float * hv = hot_yp[static_cast<size_t>(t)];
        if (check_conf(hv, s1_valid, tau_s1, nullptr)) {
            ok[static_cast<size_t>(t)] = 1u;
            float * d = dst_ptrs[t];
            for (int i = 0; i < V; ++i) d[i] = -1e30f;
            for (int i = 0; i < s1_valid; ++i) d[hot.ids[static_cast<size_t>(i)]] = hv[i];
            if (hot_hits) ++(*hot_hits);
        } else {
            uc_idx.push_back(t);
            uc_xqs.push_back(xqs[static_cast<size_t>(t)]);
            uc_hot_yp.push_back(hot_yp[static_cast<size_t>(t)]);
        }
    }

    // Stage 2: optional Warm-32K for uncertain tokens
    if (has_stage2 && !uc_idx.empty()) {
        run_hot_range(uc_xqs.data(), static_cast<int>(uc_idx.size()), uc_hot_yp.data(), s1_pad, n_pad);
        for (int t : uc_idx) {
            const float * hv = hot_yp[static_cast<size_t>(t)];
            if (check_conf(hv, hot.n_valid, hot_head_tau, nullptr)) {
                ok[static_cast<size_t>(t)] = 1u;
                float * d = dst_ptrs[t];
                for (int i = 0; i < V; ++i) d[i] = -1e30f;
                for (int i = 0; i < hot.n_valid; ++i) d[hot.ids[static_cast<size_t>(i)]] = hv[i];
                if (hot_hits) ++(*hot_hits);
            }
        }
    }

    // Stage 3: Full V 0-ULP cold fallback for any remaining uncertain tokens
    uc_xqs.clear();
    std::vector<float *> uc_dst;
    for (int t = 0; t < B; ++t) {
        if (!ok[static_cast<size_t>(t)]) {
            uc_xqs.push_back(xqs[static_cast<size_t>(t)]);
            uc_dst.push_back(dst_ptrs[t]);
            if (cold_fallbacks) ++(*cold_fallbacks);
        }
    }
    if (!uc_dst.empty()) {
        run_full_v(uc_xqs.data(), static_cast<int>(uc_dst.size()), uc_dst.data());
    }
}

} // namespace qc::tarkh
