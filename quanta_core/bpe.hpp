// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once

#include "gguf.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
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
            // GGUF LLAMA_TOKEN_TYPE_CONTROL (3) and LLAMA_TOKEN_TYPE_USER_DEFINED (4, e.g. MiniCPM5 <think>/<\/think>)
            // must both be matched as atomic special tokens before BPE pre-tokenization.
            const int64_t tt = (ttype_kv && i < ttype_kv->arr_i.size()) ? ttype_kv->arr_i[i] : 0;
            bool is_ctrl = (tt == 3 || tt == 4);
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
        pre_type_ = gguf.get_str("tokenizer.ggml.pre", "");
        tok_model_ = gguf.get_str("tokenizer.ggml.model", "gpt2");
        is_spm_ = (tok_model_ == "llama");
        scores_.clear();
        if (const auto * sc_kv = gguf.get_kv("tokenizer.ggml.scores")) {
            scores_ = sc_kv->arr_f;
        }
        token_types_.clear();
        if (ttype_kv) {
            token_types_ = ttype_kv->arr_i;
        }
        add_space_prefix_ = gguf.get_bool("tokenizer.ggml.add_space_prefix", is_spm_);
        prepend_scheme_ = gguf.get_str("tokenizer.ggml.metaspace.prepend_scheme", "always");
        spm_unk_id_ = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.unknown_token_id", 0));
        spm_byte_ids_.fill(-1);
        if (is_spm_) {
            for (size_t i = 0; i < tokens_.size(); ++i) {
                const int64_t tt = (i < token_types_.size()) ? token_types_[i] : 0;
                const auto & s = tokens_[i];
                if ((tt == 6 || s.size() == 6) && s.size() == 6 &&
                    s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
                    auto hex_n = [](char c) -> int {
                        if (c >= '0' && c <= '9') return c - '0';
                        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                        return -1;
                    };
                    const int hi = hex_n(s[3]), lo = hex_n(s[4]);
                    if (hi >= 0 && lo >= 0) {
                        spm_byte_ids_[static_cast<size_t>((hi << 4) | lo)] = static_cast<int32_t>(i);
                    }
                }
            }
        }
        // Match llama.cpp llama-vocab.cpp pre-tokenizer profiles:
        // - qwen2 / qwen4 / qwen35: single-digit \p{N} + Qwen2/Qwen35 regex (qwen4 sets ignore_merges=true)
        // - minicpm5: \p{N}{1,3} + Qwen2 regex + ignore_merges=true
        // - inkling2 / gpt4o: \p{N}{1,3} + o200k regex (splits camelCase/upper+lower & trailing '/') + ignore_merges=true
        single_digit_ = (pre_type_ == "qwen2" || pre_type_ == "qwen4" || pre_type_ == "qwen35" ||
                         pre_type_ == "deepseek-r1-qwen");
        gpt4o_mode_ = (pre_type_ == "inkling2" || pre_type_ == "gpt-4o" || pre_type_ == "o200k");
        ignore_merges_ = (pre_type_ == "qwen4" || pre_type_ == "minicpm5" || pre_type_ == "inkling2" ||
                          pre_type_ == "gpt-4o" || pre_type_ == "o200k");
        special_first_chars_.fill(0);
        for (const auto & [sp, id] : specials_) {
            (void)id;
            if (!sp.empty()) special_first_chars_[static_cast<uint8_t>(sp[0])] = 1;
        }
        // Pre-decode regular tokens to raw UTF-8 bytes
        decoded_.resize(tokens_.size());
        for (size_t i = 0; i < tokens_.size(); ++i) {
            const int64_t tt = (ttype_kv && i < ttype_kv->arr_i.size()) ? ttype_kv->arr_i[i] : 0;
            bool is_sp = (tt == 3 || tt == 4);
            if (is_spm_) {
                if (is_sp) {
                    decoded_[i] = tokens_[i];
                } else if (tt == 6 && tokens_[i].size() == 6 &&
                           tokens_[i][0] == '<' && tokens_[i][1] == '0' && tokens_[i][2] == 'x' && tokens_[i][5] == '>') {
                    auto hex_n = [](char c) -> int {
                        if (c >= '0' && c <= '9') return c - '0';
                        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                        return 0;
                    };
                    const uint8_t b = static_cast<uint8_t>((hex_n(tokens_[i][3]) << 4) | hex_n(tokens_[i][4]));
                    decoded_[i].assign(1, static_cast<char>(b));
                } else {
                    decoded_[i] = spm_unescape(tokens_[i]);
                }
            } else {
                decoded_[i] = is_sp ? tokens_[i] : gpt2_unicode_to_bytes(tokens_[i]);
            }
        }
    }

    void load_from_memory(const std::vector<std::string> & tokens,
                          const std::vector<std::string> & merges,
                          const std::string & pre_type,
                          const std::vector<int32_t> & special_ids = {}) {
        init_byte_tables();
        tokens_ = tokens;
        token_to_id_.clear();
        token_to_id_.reserve(tokens_.size() * 2 + 8);
        is_special_.assign(tokens_.size(), 0);
        specials_.clear();
        for (int32_t sid : special_ids) {
            if (sid >= 0 && static_cast<size_t>(sid) < tokens_.size()) is_special_[static_cast<size_t>(sid)] = 1;
        }
        for (size_t i = 0; i < tokens_.size(); ++i) {
            const int32_t id = static_cast<int32_t>(i);
            token_to_id_[tokens_[i]] = id;
            if (is_special_[i] && !tokens_[i].empty()) specials_.emplace_back(tokens_[i], id);
        }
        std::sort(specials_.begin(), specials_.end(),
                  [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });
        merges_.clear();
        for (size_t r = 0; r < merges.size(); ++r) merges_[merges[r]] = static_cast<int32_t>(r);
        pre_type_ = pre_type;
        single_digit_ = (pre_type_ == "qwen2" || pre_type_ == "qwen4" || pre_type_ == "qwen35" || pre_type_ == "deepseek-r1-qwen");
        gpt4o_mode_ = (pre_type_ == "inkling2" || pre_type_ == "gpt-4o" || pre_type_ == "o200k");
        ignore_merges_ = (pre_type_ == "qwen4" || pre_type_ == "minicpm5" || pre_type_ == "inkling2" || pre_type_ == "gpt-4o" || pre_type_ == "o200k");

        // Auto-detect SentencePiece / HF Metaspace+ByteFallback BPE (e.g. Nanbeige4.3-3B, Llama-SPM, Gemma)
        auto hex_n = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            return -1;
        };
        auto parse_spm_byte = [&](const std::string & s, uint8_t & out_b) -> bool {
            if (s.size() != 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return false;
            const int hi = hex_n(s[3]), lo = hex_n(s[4]);
            if (hi < 0 || lo < 0) return false;
            out_b = static_cast<uint8_t>((hi << 4) | lo);
            return true;
        };
        const bool has_spm_nl = (token_to_id_.find("<0x0A>") != token_to_id_.end());
        const bool has_metaspace = (token_to_id_.find("\xE2\x96\x81") != token_to_id_.end());
        is_spm_ = has_spm_nl && has_metaspace;
        add_space_prefix_ = is_spm_;
        prepend_scheme_ = is_spm_ ? "first" : "always";
        spm_unk_id_ = 0;
        spm_byte_ids_.fill(-1);
        scores_.clear();
        token_types_.clear();
        if (is_spm_) {
            for (size_t i = 0; i < tokens_.size(); ++i) {
                uint8_t b = 0;
                if (parse_spm_byte(tokens_[i], b)) {
                    spm_byte_ids_[static_cast<size_t>(b)] = static_cast<int32_t>(i);
                }
            }
            if (auto it = token_to_id_.find("<unk>"); it != token_to_id_.end()) spm_unk_id_ = it->second;
        }
        if (auto it = token_to_id_.find("<|im_end|>"); it != token_to_id_.end()) eos_id_ = it->second;
        else if (auto it2 = token_to_id_.find("</s>"); it2 != token_to_id_.end()) eos_id_ = it2->second;
        else if (auto it3 = token_to_id_.find("<|endoftext|>"); it3 != token_to_id_.end()) eos_id_ = it3->second;
        if (auto it = token_to_id_.find("<s>"); it != token_to_id_.end()) bos_id_ = it->second;

        special_first_chars_.fill(0);
        for (const auto & [sp, id] : specials_) { (void)id; if (!sp.empty()) special_first_chars_[static_cast<uint8_t>(sp[0])] = 1; }
        decoded_.resize(tokens_.size());
        for (size_t i = 0; i < tokens_.size(); ++i) {
            if (is_special_[i]) {
                decoded_[i] = tokens_[i];
            } else if (is_spm_) {
                uint8_t b = 0;
                if (parse_spm_byte(tokens_[i], b)) {
                    decoded_[i].assign(1, static_cast<char>(b));
                } else {
                    decoded_[i] = spm_unescape(tokens_[i]);
                }
            } else {
                decoded_[i] = gpt2_unicode_to_bytes(tokens_[i]);
            }
        }
    }

    int32_t eos_id() const { return eos_id_; }
    int32_t bos_id() const { return bos_id_; }
    bool add_bos_token() const { return add_bos_; }
    void set_eos_id(int32_t id) { eos_id_ = id; }
    void set_bos_id(int32_t id) { bos_id_ = id; }
    void set_add_bos(bool v) { add_bos_ = v; }
    void set_chat_template(std::string tmpl) { chat_template_ = std::move(tmpl); }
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
        auto match_special = [&](size_t p, size_t & sp_len, int32_t & sp_id) -> bool {
            if (!parse_special || !special_first_chars_[static_cast<uint8_t>(text[p])]) return false;
            for (const auto & [sp, id] : specials_) {
                if (p + sp.size() <= text.size() && text.compare(p, sp.size(), sp) == 0) {
                    sp_len = sp.size();
                    sp_id = id;
                    return true;
                }
            }
            return false;
        };
        size_t pos = 0;
        while (pos < text.size()) {
            size_t sp_len = 0;
            int32_t sp_id = -1;
            if (match_special(pos, sp_len, sp_id)) {
                out.push_back(sp_id);
                pos += sp_len;
                continue;
            }
            // Advance until an ACTUAL special token starts (never falsely split on C++ '<' like vector<int> or i < n!)
            size_t next_sp = pos + 1;
            if (parse_special && !specials_.empty()) {
                while (next_sp < text.size()) {
                    size_t ml = 0; int32_t mid = -1;
                    if (match_special(next_sp, ml, mid)) break;
                    ++next_sp;
                }
            } else {
                next_sp = text.size();
            }
            if (is_spm_) {
                encode_spm_segment(text.substr(pos, next_sp - pos), out.empty(), out);
            } else {
                encode_plain(text.substr(pos, next_sp - pos), out);
            }
            pos = next_sp;
        }
        return out;
    }

    bool is_spm() const { return is_spm_; }

private:
    std::vector<std::string> tokens_;
    std::vector<std::string> decoded_;
    std::vector<uint8_t> is_special_;
    std::vector<float> scores_;
    std::vector<int64_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merges_;
    std::vector<std::pair<std::string, int32_t>> specials_;
    std::array<uint8_t, 256> special_first_chars_{};
    std::array<int32_t, 256> spm_byte_ids_{};
    int32_t eos_id_ = 200006;
    int32_t bos_id_ = 0;
    int32_t spm_unk_id_ = 0;
    bool add_bos_ = false;
    bool is_spm_ = false;
    bool add_space_prefix_ = false;
    std::string prepend_scheme_ = "always";
    std::string tok_model_ = "gpt2";
    bool single_digit_ = false;
    bool gpt4o_mode_ = false;
    bool ignore_merges_ = false;
    std::string pre_type_;
    std::string chat_template_;

    static std::string spm_unescape(const std::string & s) {
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size(); ) {
            if (i + 2 < s.size() &&
                static_cast<uint8_t>(s[i]) == 0xE2u &&
                static_cast<uint8_t>(s[i + 1]) == 0x96u &&
                static_cast<uint8_t>(s[i + 2]) == 0x81u) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(s[i]);
                ++i;
            }
        }
        return out;
    }

    // Exact SentencePiece BPE (llama.cpp llm_tokenizer_spm_session / HF Metaspace+BPE)
    void encode_spm_segment(const std::string & seg, bool is_first_piece, std::vector<int32_t> & out) const {
        if (seg.empty()) return;
        std::string esc;
        esc.reserve(seg.size() + 16);
        const bool want_prefix = add_space_prefix_ &&
                                 (prepend_scheme_ == "always" ||
                                  (prepend_scheme_ == "first" && is_first_piece));
        if (want_prefix && seg[0] != ' ') {
            esc.append("\xE2\x96\x81", 3);
        }
        for (char ch : seg) {
            if (ch == ' ') esc.append("\xE2\x96\x81", 3);
            else           esc.push_back(ch);
        }

        struct Sym {
            int prev = -1;
            int next = -1;
            size_t pos = 0;
            size_t len = 0;
        };
        std::vector<Sym> syms;
        syms.reserve(esc.size());
        for (size_t i = 0; i < esc.size(); ) {
            size_t clen = 1;
            (void)decode_utf8(esc.data(), esc.size(), i, clen);
            Sym s;
            s.prev = static_cast<int>(syms.size()) - 1;
            s.next = static_cast<int>(syms.size()) + 1;
            s.pos = i;
            s.len = clen;
            syms.push_back(s);
            i += clen;
        }
        if (syms.empty()) return;
        syms.back().next = -1;

        auto lookup_normal = [&](size_t pos, size_t len) -> int32_t {
            auto it = token_to_id_.find(esc.substr(pos, len));
            if (it == token_to_id_.end()) return -1;
            const int32_t id = it->second;
            if (static_cast<size_t>(id) < is_special_.size() && is_special_[static_cast<size_t>(id)]) return -1;
            if (static_cast<size_t>(id) < token_types_.size()) {
                const int64_t tt = token_types_[static_cast<size_t>(id)];
                if (tt == 3 || tt == 5 || tt == 6) return -1;
            }
            return id;
        };

        struct Bigram {
            int left;
            int right;
            float score;
            size_t size;
            bool operator<(const Bigram & o) const {
                if (score != o.score) return score < o.score;
                return left > o.left;
            }
        };
        std::priority_queue<Bigram> pq;
        auto try_add = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            const size_t comb = syms[l].len + syms[r].len;
            const int32_t id = lookup_normal(syms[l].pos, comb);
            if (id < 0) return;
            float sc = 0.0f;
            if (!merges_.empty()) {
                std::string pair;
                pair.reserve(comb + 1);
                pair.append(esc, syms[l].pos, syms[l].len);
                pair.push_back(' ');
                pair.append(esc, syms[r].pos, syms[r].len);
                auto mit = merges_.find(pair);
                if (mit == merges_.end()) return;
                sc = -static_cast<float>(mit->second);
            } else {
                sc = (static_cast<size_t>(id) < scores_.size())
                    ? scores_[static_cast<size_t>(id)]
                    : -static_cast<float>(id);
            }
            pq.push(Bigram{l, r, sc, comb});
        };
        for (int i = 1; i < static_cast<int>(syms.size()); ++i) {
            try_add(i - 1, i);
        }

        while (!pq.empty()) {
            const Bigram bg = pq.top();
            pq.pop();
            auto & sl = syms[bg.left];
            auto & sr = syms[bg.right];
            if (sl.len == 0 || sr.len == 0 || sl.next != bg.right || sl.len + sr.len != bg.size) {
                continue;
            }
            sl.len += sr.len;
            sr.len = 0;
            sl.next = sr.next;
            if (sr.next >= 0) syms[sr.next].prev = bg.left;
            try_add(sl.prev, bg.left);
            try_add(bg.left, sl.next);
        }

        for (int i = 0; i >= 0; i = syms[i].next) {
            const auto & s = syms[i];
            if (s.len == 0) continue;
            const int32_t id = lookup_normal(s.pos, s.len);
            if (id >= 0) {
                out.push_back(id);
            } else {
                for (size_t k = 0; k < s.len; ++k) {
                    const uint8_t b = static_cast<uint8_t>(esc[s.pos + k]);
                    const int32_t bid = spm_byte_ids_[b];
                    out.push_back(bid >= 0 ? bid : spm_unk_id_);
                }
            }
        }
    }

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

    static uint32_t decode_utf8(const char * s, size_t n, size_t pos, size_t & len) {
        const uint8_t c = static_cast<uint8_t>(s[pos]);
        if ((c & 0x80u) == 0) { len = 1; return c; }
        if ((c & 0xE0u) == 0xC0u && pos + 1 < n && (static_cast<uint8_t>(s[pos + 1]) & 0xC0u) == 0x80u) {
            len = 2;
            return ((c & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
        }
        if ((c & 0xF0u) == 0xE0u && pos + 2 < n &&
            (static_cast<uint8_t>(s[pos + 1]) & 0xC0u) == 0x80u &&
            (static_cast<uint8_t>(s[pos + 2]) & 0xC0u) == 0x80u) {
            len = 3;
            return ((c & 0x0Fu) << 12) |
                   ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
                   (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
        }
        if ((c & 0xF8u) == 0xF0u && pos + 3 < n &&
            (static_cast<uint8_t>(s[pos + 1]) & 0xC0u) == 0x80u &&
            (static_cast<uint8_t>(s[pos + 2]) & 0xC0u) == 0x80u &&
            (static_cast<uint8_t>(s[pos + 3]) & 0xC0u) == 0x80u) {
            len = 4;
            return ((c & 0x07u) << 18) |
                   ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
                   ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
                   (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
        }
        len = 1;
        return c;
    }

    static bool is_cp_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp < 0x80u) return false;
        if (cp >= 0x00C0u && cp <= 0x02FFu) return cp != 0x00D7u && cp != 0x00F7u; // Latin-1..Ext (excl. × ÷)
        if (cp >= 0x0300u && cp <= 0x036Fu) return true; // Combining marks (\p{M})
        if (cp >= 0x0370u && cp <= 0x1FFFu) return cp != 0x037Eu && cp != 0x0387u; // Greek/Cyrillic/Hebrew/Arabic/Indic/LatExt
        if (cp >= 0x3040u && cp <= 0x30FFu) return true; // Hiragana/Katakana
        if (cp >= 0x3400u && cp <= 0x9FFFu) return true; // CJK Unified Ideographs
        if (cp >= 0xAC00u && cp <= 0xD7AFu) return true; // Hangul
        if (cp >= 0xF900u && cp <= 0xFAFFu) return true; // CJK Compat
        if (cp >= 0xFB00u && cp <= 0xFDFFu) return true; // Ligatures/Arabic
        if (cp >= 0xFE70u && cp <= 0xFEFFu) return true;
        if ((cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au)) return true;
        if (cp >= 0x20000u && cp <= 0x2EBF0u) return true; // CJK Ext B..F
        return false;
    }
    static bool is_cp_upper(uint32_t cp) { return cp >= 'A' && cp <= 'Z'; }
    static bool is_cp_lower(uint32_t cp) { return cp >= 'a' && cp <= 'z'; }
    static bool is_cp_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }
    static bool is_cp_nl(uint32_t cp)    { return cp == '\r' || cp == '\n'; }
    static bool is_cp_ws(uint32_t cp)    { return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\v' || cp == '\f' || cp == 0x00A0u; }

    static size_t match_contraction(const char * s, size_t n, size_t pos) {
        if (pos + 1 >= n || s[pos] != '\'') return 0;
        auto lo = [](char ch) -> char { return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch; };
        const char c1 = lo(s[pos + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (pos + 2 < n) {
            const char c2 = lo(s[pos + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
        return 0;
    }

    // Exact Qwen2 / Qwen3.5 / Qwen4 / MiniCPM5 / GPT-4o (Inkling2) pre-tokenizer matching llama-vocab.cpp!
    // Regex (Qwen4/MiniCPM5): (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}(?:{1,3})| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    void encode_plain(const std::string & s, std::vector<int32_t> & out) const {
        const char * p = s.data();
        const size_t n = s.size();
        size_t i = 0;
        while (i < n) {
            const size_t start = i;
            size_t len0 = 1;
            const uint32_t cp0 = decode_utf8(p, n, i, len0);

            // 1) English contractions (Qwen2/Qwen4/MiniCPM5 leading branch)
            if (!gpt4o_mode_) {
                if (size_t clen = match_contraction(p, n, i); clen > 0) {
                    bpe_word(p + start, clen, out);
                    i += clen;
                    continue;
                }
            }

            // 2) [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+  (attaches single prefix punct/space like _, ., (, <, ' ' to following word!)
            bool letter_match = false;
            size_t word_start = i;
            if (is_cp_letter(cp0)) {
                letter_match = true;
            } else if (!is_cp_nl(cp0) && !is_cp_digit(cp0) && i + len0 < n) {
                size_t len1 = 1;
                const uint32_t cp1 = decode_utf8(p, n, i + len0, len1);
                if (is_cp_letter(cp1)) {
                    letter_match = true;
                    word_start = i + len0;
                }
            }
            if (letter_match) {
                size_t j = word_start;
                if (gpt4o_mode_) {
                    // GPT-4o/o200k splits camelCase/PascalCase: optional non-lower run followed by lower run, or non-lower run alone
                    size_t nl_len = 1;
                    uint32_t c0 = decode_utf8(p, n, j, nl_len);
                    bool saw_non_lower = false;
                    while (j < n) {
                        size_t cl = 1; uint32_t cc = decode_utf8(p, n, j, cl);
                        if (!is_cp_letter(cc) || is_cp_lower(cc)) break;
                        saw_non_lower = true;
                        j += cl;
                    }
                    bool saw_lower = false;
                    while (j < n) {
                        size_t cl = 1; uint32_t cc = decode_utf8(p, n, j, cl);
                        if (!is_cp_letter(cc) || is_cp_upper(cc)) break;
                        saw_lower = true;
                        j += cl;
                    }
                    if (!saw_non_lower && !saw_lower) { j += nl_len; }
                    (void)c0;
                    if (size_t clen = match_contraction(p, n, j); clen > 0) j += clen;
                } else {
                    while (j < n) {
                        size_t cl = 1; uint32_t cc = decode_utf8(p, n, j, cl);
                        if (!is_cp_letter(cc)) break;
                        j += cl;
                    }
                }
                bpe_word(p + start, j - start, out);
                i = j;
                continue;
            }

            // 3) Digits: \p{N} (1 digit for Qwen4) or \p{N}{1,3} (MiniCPM5 / Inkling2)
            if (is_cp_digit(cp0)) {
                const size_t max_d = single_digit_ ? 1 : 3;
                size_t d = 0;
                while (i < n && d < max_d) {
                    size_t cl = 1; uint32_t cc = decode_utf8(p, n, i, cl);
                    if (!is_cp_digit(cc)) break;
                    i += cl;
                    ++d;
                }
                bpe_word(p + start, i - start, out);
                continue;
            }

            // 4)  ?[^\s\p{L}\p{N}]+[\r\n]* (optional single space + punctuation/operators + trailing newlines)
            bool punct_match = false;
            size_t p_pos = i;
            if (!is_cp_ws(cp0) && !is_cp_letter(cp0) && !is_cp_digit(cp0)) {
                punct_match = true;
            } else if (cp0 == ' ' && i + 1 < n) {
                size_t len1 = 1;
                const uint32_t cp1 = decode_utf8(p, n, i + 1, len1);
                if (!is_cp_ws(cp1) && !is_cp_letter(cp1) && !is_cp_digit(cp1)) {
                    punct_match = true;
                    p_pos = i + 1;
                }
            }
            if (punct_match) {
                size_t j = p_pos;
                while (j < n) {
                    size_t cl = 1; uint32_t cc = decode_utf8(p, n, j, cl);
                    if (is_cp_ws(cc) || is_cp_letter(cc) || is_cp_digit(cc)) break;
                    j += cl;
                }
                while (j < n && (p[j] == '\r' || p[j] == '\n' || (gpt4o_mode_ && p[j] == '/'))) ++j;
                bpe_word(p + start, j - start, out);
                i = j;
                continue;
            }

            // 5/6/7) Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
            // Scan contiguous whitespace; if it contains \r/\n, consume up to the end of the last \r/\n in that run.
            // Otherwise, if followed by a non-whitespace char and run length > 1, leave the LAST space for the next chunk!
            size_t j = i;
            size_t last_nl_end = 0;
            size_t prev_ws_pos = i;
            while (j < n) {
                size_t cl = 1; uint32_t cc = decode_utf8(p, n, j, cl);
                if (!is_cp_ws(cc)) break;
                prev_ws_pos = j;
                j += cl;
                if (is_cp_nl(cc)) last_nl_end = j;
            }
            if (last_nl_end > start) {
                i = last_nl_end;
            } else if (j < n && prev_ws_pos > start) {
                // \s+(?!\S): consume all but the final whitespace char so indentation leaves 1 space to attach to next token!
                i = prev_ws_pos;
            } else {
                i = j;
            }
            if (i == start) i = start + len0; // Safety forward progress
            bpe_word(p + start, i - start, out);
        }
    }

    void bpe_word(const char * data, size_t len, std::vector<int32_t> & out) const {
        if (len == 0) return;
        if (ignore_merges_) {
            std::string whole;
            whole.reserve(len * 2);
            for (size_t i = 0; i < len; ++i) whole += byte_to_u8_[static_cast<uint8_t>(data[i])];
            auto it = token_to_id_.find(whole);
            if (it != token_to_id_.end()) {
                out.push_back(it->second);
                return;
            }
        }
        std::vector<std::string> syms;
        syms.reserve(len);
        for (size_t i = 0; i < len; ++i) {
            syms.push_back(byte_to_u8_[static_cast<uint8_t>(data[i])]);
        }
        std::string pair;
        while (syms.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = std::string::npos;
            if (!merges_.empty()) {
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
            } else {
                // Exact tiktoken byte_pair_merge: lowest non-special token rank wins!
                for (size_t i = 0; i + 1 < syms.size(); ++i) {
                    pair.clear();
                    pair.append(syms[i]);
                    pair.append(syms[i + 1]);
                    auto it = token_to_id_.find(pair);
                    if (it != token_to_id_.end() && it->second < best_rank &&
                        (static_cast<size_t>(it->second) >= is_special_.size() || !is_special_[static_cast<size_t>(it->second)])) {
                        best_rank = it->second;
                        best_idx = i;
                    }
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
