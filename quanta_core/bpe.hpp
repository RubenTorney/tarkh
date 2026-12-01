#pragma once

#include "gguf.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qc {

class BpeTokenizer {
public:
    void load(const GgufFile & gguf) {
        init_byte_tables();
        const auto * tok_kv = gguf.get_kv("tokenizer.ggml.tokens");
        if (!tok_kv || tok_kv->arr_s.empty()) {
            throw std::runtime_error("GGUF missing tokenizer.ggml.tokens");
        }
        tokens_ = tok_kv->arr_s;
        token_to_id_.reserve(tokens_.size() * 2);
        const auto * ttype_kv = gguf.get_kv("tokenizer.ggml.token_type");

        for (size_t i = 0; i < tokens_.size(); ++i) {
            const int32_t id = static_cast<int32_t>(i);
            token_to_id_[tokens_[i]] = id;
            bool is_ctrl = (ttype_kv && i < ttype_kv->arr_i.size() && ttype_kv->arr_i[i] == 3);
            if (!is_ctrl && tokens_[i].size() >= 4 &&
                tokens_[i].rfind("<|", 0) == 0 &&
                tokens_[i].compare(tokens_[i].size() - 2, 2, "|>") == 0) {
                is_ctrl = true;
            }
            if (is_ctrl && !tokens_[i].empty()) {
                specials_.emplace_back(tokens_[i], id);
            }
        }
        // Sort specials longest-first for greedy matching
        std::sort(specials_.begin(), specials_.end(),
                  [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });

        if (const auto * m_kv = gguf.get_kv("tokenizer.ggml.merges")) {
            merges_.reserve(m_kv->arr_s.size() * 2);
            for (size_t rank = 0; rank < m_kv->arr_s.size(); ++rank) {
                merges_[m_kv->arr_s[rank]] = static_cast<int32_t>(rank);
            }
        }

        eos_id_ = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.eos_token_id", 200006));
        chat_template_ = gguf.get_str("tokenizer.chat_template", "");
        // Pre-decode regular tokens to raw UTF-8 bytes
        decoded_.resize(tokens_.size());
        for (size_t i = 0; i < tokens_.size(); ++i) {
            bool is_sp = (ttype_kv && i < ttype_kv->arr_i.size() && ttype_kv->arr_i[i] == 3);
            decoded_[i] = is_sp ? tokens_[i] : gpt2_unicode_to_bytes(tokens_[i]);
        }
    }

    int32_t eos_id() const { return eos_id_; }
    const std::string & chat_template() const { return chat_template_; }
    int32_t find_token(const std::string & s) const {
        auto it = token_to_id_.find(s);
        return it == token_to_id_.end() ? -1 : it->second;
    }

    const std::string & decode_piece(int32_t id) const {
        static const std::string kEmpty;
        if (id < 0 || static_cast<size_t>(id) >= decoded_.size()) return kEmpty;
        return decoded_[static_cast<size_t>(id)];
    }

    std::string decode(const std::vector<int32_t> & ids) const {
        std::string out;
        for (int32_t id : ids) out += decode_piece(id);
        return out;
    }

    std::vector<int32_t> encode(const std::string & text, bool parse_special = true) const {
        std::vector<int32_t> out;
        size_t pos = 0;
        while (pos < text.size()) {
            if (parse_special && text[pos] == '<' && pos + 1 < text.size() && text[pos + 1] == '|') {
                bool matched = false;
                for (const auto & [sp, id] : specials_) {
                    if (text.compare(pos, sp.size(), sp) == 0) {
                        out.push_back(id);
                        pos += sp.size();
                        matched = true;
                        break;
                    }
                }
                if (matched) continue;
            }
            // Find next potential special token boundary
            size_t next_sp = parse_special ? text.find("<|", pos + (text[pos] == '<' ? 1 : 0)) : std::string::npos;
            if (next_sp == std::string::npos) next_sp = text.size();
            encode_plain(text.substr(pos, next_sp - pos), out);
            pos = next_sp;
        }
        return out;
    }

private:
    std::vector<std::string> tokens_;
    std::vector<std::string> decoded_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merges_;
    std::vector<std::pair<std::string, int32_t>> specials_;
    int32_t eos_id_ = 200006;
    std::string chat_template_;

    std::string byte_to_u8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void init_byte_tables() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t extra = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
            byte_to_u8_[b] = cp_to_utf8(cp);
            cp_to_byte_[cp] = static_cast<uint8_t>(b);
        }
    }

    std::string gpt2_unicode_to_bytes(const std::string & s) const {
        std::string out;
        out.reserve(s.size());
        size_t i = 0;
        while (i < s.size()) {
            uint8_t c = static_cast<uint8_t>(s[i]);
            uint32_t cp = 0;
            size_t len = 1;
            if ((c & 0x80) == 0) { cp = c; len = 1; }
            else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
                cp = ((c & 0x1F) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3F); len = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
                cp = ((c & 0x0F) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 6) | (static_cast<uint8_t>(s[i + 2]) & 0x3F); len = 3;
            } else {
                out.push_back(static_cast<char>(c)); ++i; continue;
            }
            auto it = cp_to_byte_.find(cp);
            if (it != cp_to_byte_.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                out.append(s, i, len);
            }
            i += len;
        }
        return out;
    }

    static bool is_ascii_letter(unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80;
    }
    static bool is_ascii_digit(unsigned char c) { return c >= '0' && c <= '9'; }
    static bool is_ws_non_nl(unsigned char c) { return c == ' ' || c == '\t'; }

    // GPT-2 / Tiktoken-style pre-tokenization chunks
    void encode_plain(const std::string & s, std::vector<int32_t> & out) const {
        size_t i = 0;
        const size_t n = s.size();
        while (i < n) {
            size_t start = i;
            unsigned char c = static_cast<unsigned char>(s[i]);
            if (c == '\r' || c == '\n') {
                while (i < n && (s[i] == '\r' || s[i] == '\n')) ++i;
            } else if (is_ws_non_nl(c)) {
                // Single leading space attaches to following word/punct, runs of spaces group
                if (c == ' ' && i + 1 < n && !is_ws_non_nl(static_cast<unsigned char>(s[i + 1])) &&
                    s[i + 1] != '\r' && s[i + 1] != '\n') {
                    ++i;
                    unsigned char c2 = static_cast<unsigned char>(s[i]);
                    if (is_ascii_letter(c2)) {
                        while (i < n && is_ascii_letter(static_cast<unsigned char>(s[i]))) ++i;
                    } else if (is_ascii_digit(c2)) {
                        // Match up to 3 digits (o200k / tiktoken style)
                        size_t d = 0;
                        while (i < n && is_ascii_digit(static_cast<unsigned char>(s[i])) && d < 3) { ++i; ++d; }
                    } else {
                        while (i < n && !is_ascii_letter(static_cast<unsigned char>(s[i])) &&
                               !is_ascii_digit(static_cast<unsigned char>(s[i])) &&
                               !is_ws_non_nl(static_cast<unsigned char>(s[i])) &&
                               s[i] != '\r' && s[i] != '\n') ++i;
                    }
                } else {
                    while (i < n && is_ws_non_nl(static_cast<unsigned char>(s[i]))) ++i;
                }
            } else if (is_ascii_letter(c)) {
                while (i < n && is_ascii_letter(static_cast<unsigned char>(s[i]))) ++i;
            } else if (is_ascii_digit(c)) {
                size_t d = 0;
                while (i < n && is_ascii_digit(static_cast<unsigned char>(s[i])) && d < 3) { ++i; ++d; }
            } else {
                while (i < n && !is_ascii_letter(static_cast<unsigned char>(s[i])) &&
                       !is_ascii_digit(static_cast<unsigned char>(s[i])) &&
                       !is_ws_non_nl(static_cast<unsigned char>(s[i])) &&
                       s[i] != '\r' && s[i] != '\n') ++i;
            }
            bpe_word(s.data() + start, i - start, out);
        }
    }

    void bpe_word(const char * data, size_t len, std::vector<int32_t> & out) const {
        if (len == 0) return;
        std::vector<std::string> syms;
        syms.reserve(len);
        for (size_t i = 0; i < len; ++i) {
            syms.push_back(byte_to_u8_[static_cast<uint8_t>(data[i])]);
        }
        std::string pair;
        while (syms.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                pair.clear();
                pair.append(syms[i]);
                pair.push_back(' ');
                pair.append(syms[i + 1]);
                auto it = merges_.find(pair);
                if (it != merges_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1));
        }
        for (const auto & sym : syms) {
            auto it = token_to_id_.find(sym);
            if (it != token_to_id_.end()) {
                out.push_back(it->second);
            } else {
                // Fallback single bytes
                for (unsigned char ch : gpt2_unicode_to_bytes(sym)) {
                    auto bit = token_to_id_.find(byte_to_u8_[ch]);
                    if (bit != token_to_id_.end()) out.push_back(bit->second);
                }
            }
        }
    }
};

} // namespace qc
