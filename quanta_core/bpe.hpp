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
        is_special_.assign(tokens_.size(), 0);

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
                is_special_[i] = 1;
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
        bos_id_ = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.bos_token_id", 0));
        add_bos_ = gguf.get_bool("tokenizer.ggml.add_bos_token", false);
        chat_template_ = gguf.get_str("tokenizer.chat_template", "");
        // Pre-decode regular tokens to raw UTF-8 bytes
        decoded_.resize(tokens_.size());
        for (size_t i = 0; i < tokens_.size(); ++i) {
            bool is_sp = (ttype_kv && i < ttype_kv->arr_i.size() && ttype_kv->arr_i[i] == 3);
            decoded_[i] = is_sp ? tokens_[i] : gpt2_unicode_to_bytes(tokens_[i]);
        }
    }

    int32_t eos_id() const { return eos_id_; }
    int32_t bos_id() const { return bos_id_; }
    bool add_bos_token() const { return add_bos_; }
    int vocab_size() const { return static_cast<int>(decoded_.size()); }
    bool is_special_id(int32_t id) const {
        return id >= 0 && static_cast<size_t>(id) < is_special_.size() && is_special_[static_cast<size_t>(id)] != 0;
    }
    const std::string & chat_template() const { return chat_template_; }

    // Wave 10: Bit-exact Multi-Script UTF-8 Codec for `--codec <scripts>` lm_head slicing.
    // Every script codec keeps 100% of ASCII/Code, Math/Arrows/Box/Punct/Dingbats (U+2000..U+27FF),
    // Greek math (U+0370..U+03FF), special tokens, and all 256 raw single-byte BPE fallbacks,
    // PLUS the user-chosen alphabet(s) (Latin/FR/EU, Cyrillic/RU/UK, Chinese/CJK, Japanese/JA,
    // Korean/KO, Arabic/AR, Indic/Devanagari, or Code-only). Unused scripts' OS pages are evicted!
    enum ScriptMask : uint32_t {
        kScriptCode       = 0u,         // ASCII + Code + Math/Arrows/Punct + Greek math
        kScriptLatin      = 1u << 0,    // FR/EN/ES/DE/IT/PT/PL/CZ/Nordic (U+0080..U+024F, U+FB00..U+FB06)
        kScriptCyrillic   = 1u << 1,    // RU/UK/BG/SR/KK (U+0400..U+052F)
        kScriptCjk        = 1u << 2,    // ZH Hanzi / CJK Unified + Punct + Fullwidth
        kScriptJapanese   = 1u << 3,    // JA Hiragana + Katakana + Kanji + Fullwidth
        kScriptKorean     = 1u << 4,    // KO Hangul Jamo + Syllables + CJK Punct
        kScriptArabic     = 1u << 5,    // AR/FA/UR Arabic + Presentation Forms
        kScriptIndic      = 1u << 6,    // HI/BN/TA/TE/MR Devanagari + Indic (U+0900..U+0DFF)
        kScriptFull       = 0xFFFFFFFFu // All 248K tokens (no slicing)
    };

    static uint32_t parse_codec_mask(const std::string & spec) {
        if (spec.empty() || spec == "full" || spec == "all" || spec == "auto") return kScriptFull;
        uint32_t mask = 0u;
        bool any_token = false;
        size_t pos = 0;
        while (pos <= spec.size()) {
            size_t comma = spec.find(',', pos);
            std::string tok = (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
            for (char & ch : tok) {
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            }
            if (!tok.empty()) {
                any_token = true;
                if (tok == "full" || tok == "all") return kScriptFull;
                else if (tok == "code" || tok == "ascii" || tok == "en") { /* base ASCII+Code+Math */ }
                else if (tok == "latin" || tok == "eu" || tok == "fr" || tok == "es" || tok == "de" || tok == "it" || tok == "pt") mask |= kScriptLatin;
                else if (tok == "cyrillic" || tok == "ru" || tok == "russian" || tok == "uk" || tok == "slavic") mask |= kScriptCyrillic;
                else if (tok == "cjk" || tok == "zh" || tok == "chinese" || tok == "han") mask |= kScriptCjk;
                else if (tok == "japanese" || tok == "ja" || tok == "jp" || tok == "kana") mask |= kScriptJapanese;
                else if (tok == "korean" || tok == "ko" || tok == "kr" || tok == "hangul") mask |= kScriptKorean;
                else if (tok == "arabic" || tok == "ar" || tok == "fa" || tok == "persian") mask |= kScriptArabic;
                else if (tok == "indic" || tok == "devanagari" || tok == "hi" || tok == "hindi") mask |= kScriptIndic;
                else return kScriptFull; // unknown spec -> safe fallback to full
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        return any_token ? mask : kScriptFull;
    }

    static bool is_script_codec_piece(const std::string & s, uint32_t mask) {
        if (mask == kScriptFull) return true;
        const size_t n = s.size();
        if (n == 0) return false;
        if (n == 1) return true; // Keep all 256 single-byte BPE fallback tokens (0x00..0xFF)
        const bool allow_latin  = (mask & kScriptLatin) != 0;
        const bool allow_cyr    = (mask & kScriptCyrillic) != 0;
        const bool allow_cjk    = (mask & kScriptCjk) != 0;
        const bool allow_ja     = (mask & kScriptJapanese) != 0;
        const bool allow_ko     = (mask & kScriptKorean) != 0;
        const bool allow_ar     = (mask & kScriptArabic) != 0;
        const bool allow_indic  = (mask & kScriptIndic) != 0;
        const bool allow_han    = allow_cjk || allow_ja;
        size_t i = 0;
        while (i < n) {
            const uint8_t c = static_cast<uint8_t>(s[i]);
            if (c < 0x80u) {
                ++i;
                continue;
            }
            if ((c & 0xE0u) == 0xC0u) {
                if (i + 1 < n && (static_cast<uint8_t>(s[i + 1]) & 0xC0u) == 0x80u) {
                    const uint32_t cp = (static_cast<uint32_t>(c & 0x1Fu) << 6) |
                                        static_cast<uint32_t>(static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
                    if ((cp >= 0x0370u && cp <= 0x03FFu) ||                 // Greek math (always kept)
                        (allow_latin && cp <= 0x024Fu) ||                   // Latin-1 / Ext-A / Ext-B
                        (allow_cyr   && cp >= 0x0400u && cp <= 0x052Fu) ||  // Cyrillic + Supplement
                        (allow_ar    && ((cp >= 0x0600u && cp <= 0x06FFu) || (cp >= 0x0750u && cp <= 0x077Fu)))) {
                        i += 2;
                        continue;
                    }
                    return false;
                }
                if (i + 1 == n) {
                    if ((allow_latin && c >= 0xC2u && c <= 0xC9u) ||
                        (allow_cyr   && c >= 0xD0u && c <= 0xD4u) ||
                        (allow_ar    && c >= 0xD8u && c <= 0xDDu)) {
                        ++i;
                        continue;
                    }
                }
                return false;
            }
            if ((c & 0xF0u) == 0xE0u) {
                if (i + 2 < n &&
                    (static_cast<uint8_t>(s[i + 1]) & 0xC0u) == 0x80u &&
                    (static_cast<uint8_t>(s[i + 2]) & 0xC0u) == 0x80u) {
                    const uint32_t cp = (static_cast<uint32_t>(c & 0x0Fu) << 12) |
                                        (static_cast<uint32_t>(static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                                        static_cast<uint32_t>(static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
                    if ((cp >= 0x2000u && cp <= 0x27FFu) ||                 // Punct/Euro/Arrows/Math/Box/Dingbats
                        (allow_latin && cp >= 0xFB00u && cp <= 0xFB06u) ||  // Latin ligatures
                        (allow_indic && cp >= 0x0900u && cp <= 0x0DFFu) ||  // Devanagari & Indic
                        (allow_ja    && ((cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x31F0u && cp <= 0x31FFu))) || // Hiragana+Katakana
                        (allow_han   && ((cp >= 0x2E80u && cp <= 0x303Fu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
                                         (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0xF900u && cp <= 0xFAFFu) ||
                                         (cp >= 0xFF00u && cp <= 0xFFEFu))) ||
                        (allow_ko    && ((cp >= 0x1100u && cp <= 0x11FFu) || (cp >= 0x3000u && cp <= 0x303Fu) ||
                                         (cp >= 0x3130u && cp <= 0x318Fu) || (cp >= 0xAC00u && cp <= 0xD7AFu) ||
                                         (cp >= 0xFF00u && cp <= 0xFFEFu))) ||
                        (allow_ar    && ((cp >= 0xFB50u && cp <= 0xFDFFu) || (cp >= 0xFE70u && cp <= 0xFEFFu)))) {
                        i += 3;
                        continue;
                    }
                    return false;
                }
                // Trailing partial 3-byte UTF-8 prefix matching enabled scripts
                const bool partial_ok =
                    (c == 0xE2u) ||
                    (allow_indic && c == 0xE0u) ||
                    ((allow_han || allow_ja) && ((c >= 0xE3u && c <= 0xE9u) || c == 0xEFu)) ||
                    (allow_ko && (c >= 0xEAu && c <= 0xEDu));
                if (partial_ok) {
                    if (i + 1 == n) { ++i; continue; }
                    if (i + 2 == n && (static_cast<uint8_t>(s[i + 1]) & 0xC0u) == 0x80u) { i += 2; continue; }
                }
                return false;
            }
            return false;
        }
        return true;
    }

    static bool is_latin_codec_piece(const std::string & s) {
        return is_script_codec_piece(s, kScriptLatin);
    }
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
            if (parse_special && text[pos] == '<') {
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
            size_t next_sp = parse_special ? text.find('<', pos + 1) : std::string::npos;
            if (next_sp == std::string::npos) next_sp = text.size();
            encode_plain(text.substr(pos, next_sp - pos), out);
            pos = next_sp;
        }
        return out;
    }

private:
    std::vector<std::string> tokens_;
    std::vector<std::string> decoded_;
    std::vector<uint8_t> is_special_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merges_;
    std::vector<std::pair<std::string, int32_t>> specials_;
    int32_t eos_id_ = 200006;
    int32_t bos_id_ = 0;
    bool add_bos_ = false;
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
