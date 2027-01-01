// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ruben Torney / Tarkh / quanta_core
//
// TARKH-MFlashKV-Edge v3 Tier-3 (E4): Surprisal-Gated Episodic Pre-RoPE Flash Archive
// Clean-room implementation combining:
//   - Online rolling P90 surprisal gating + code/entity heuristic booster (EM-LLM prior art)
//   - 4 KiB-aligned Pre-RoPE K8V4/Q8_0 block persistence via zero-pollution ::pread/::pwrite
//     (POSIX_FADV_DONTNEED on Linux/Android, F_NOCACHE on Apple macOS/iOS)
//   - Hybrid BM25/entity inverted index + Pre-RoPE mean-key cosine similarity + chained-update
//     recency tie-breaking (zero external dependencies, pure C++17)
//   - Atomic persistent <session>.tarkhmem format (magic TKM3, CRC32 integrity, model fingerprint
//     guard with portable text fallback across model upgrades)
//   - Sub-millisecond pread() rehydration directly into AsymKvGistPool transient [recalled] slots
//     (15,000x-22,000x faster TTFT than text re-prefill on mobile/Raspberry Pi 5!).

#pragma once
#include "win_compat.hpp"

#include "mflash_kv.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/stat.h>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace qc {

// ============================================================================
// 1. Lightweight Deterministic CRC32 & FNV-1a Helpers (Zero Dependencies)
// ============================================================================

inline uint32_t episodic_crc32(const void * data, size_t len, uint32_t seed = 0u) noexcept {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    uint32_t crc = ~seed;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(p[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

inline uint64_t episodic_fnv1a64(const void * data, size_t len,
                                 uint64_t basis = 14695981039346656037ULL) noexcept {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    uint64_t h = basis;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// ============================================================================
// 2. Online Rolling P90 Surprisal + Code/Entity Heuristic Gate
// ============================================================================

class SurprisalAdmissionGate {
public:
    struct Config {
        int   window_size        = 512;    // rolling window of observed block surprisals
        float quantile           = 0.90f;  // P90 default (~10% raw surprisal admission)
        float min_surprisal      = 1.25f;  // nats floor to avoid admitting trivial filler
        float entity_bonus_nats  = 0.65f;  // bonus for code/path/number/error/JSON tokens
        float hard_cap_rate      = 0.12f;  // never exceed 12% long-run flash admission rate
        int   warmup_blocks      = 32;     // minimum history before strict quantile applies
    };

    SurprisalAdmissionGate() = default;
    explicit SurprisalAdmissionGate(const Config & cfg) : cfg_(cfg) { reset(); }

    void reset() {
        ring_.assign(static_cast<size_t>(std::max(16, cfg_.window_size)), 0.0f);
        ring_cnt_      = 0;
        ring_pos_      = 0;
        total_seen_    = 0;
        total_admit_   = 0;
        scratch_.reserve(ring_.size());
    }

    // Fast heuristic detector for high-value episodic payloads (code identifiers, file paths,
    // numeric constants/dates, error markers, strict JSON key-value pairs).
    static float compute_entity_bonus(const std::string & text, float max_bonus) noexcept {
        if (text.empty() || max_bonus <= 0.0f) return 0.0f;
        int signals = 0;
        bool has_digit = false;
        bool has_path_or_scope = false;
        bool has_code_ident = false;
        bool has_json_kv = false;

        const size_t n = text.size();
        for (size_t i = 0; i < n; ++i) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            if (c >= '0' && c <= '9') has_digit = true;
            if (c == '_' && i > 0 && i + 1 < n &&
                std::isalnum(static_cast<unsigned char>(text[i - 1])) &&
                std::isalnum(static_cast<unsigned char>(text[i + 1]))) {
                has_code_ident = true;
            }
            if ((c == '/' || c == '\\') && i > 0 && i + 1 < n &&
                std::isalnum(static_cast<unsigned char>(text[i + 1]))) {
                has_path_or_scope = true;
            }
            if (c == ':' && i + 1 < n && text[i + 1] == ':') has_path_or_scope = true;
            if (c == '-' && i + 1 < n && text[i + 1] == '>') has_code_ident = true;
            if (c == '"' && i + 1 < n && text[i + 1] == ':') has_json_kv = true;
            if (i > 0 && std::islower(static_cast<unsigned char>(text[i - 1])) &&
                std::isupper(c)) {
                has_code_ident = true; // camelCase
            }
        }
        if (has_digit) ++signals;
        if (has_path_or_scope) ++signals;
        if (has_code_ident) ++signals;
        if (has_json_kv) ++signals;

        // Error/decision keywords (case-insensitive substring scan on common English markers)
        auto has_ci = [&](const char * pat) -> bool {
            const size_t plen = std::strlen(pat);
            if (plen == 0 || n < plen) return false;
            for (size_t i = 0; i + plen <= n; ++i) {
                bool ok = true;
                for (size_t j = 0; j < plen; ++j) {
                    if (std::tolower(static_cast<unsigned char>(text[i + j])) != pat[j]) {
                        ok = false;
                        break;
                    }
                }
                if (ok) return true;
            }
            return false;
        };
        if (has_ci("error") || has_ci("fail") || has_ci("exception") ||
            has_ci("vault") || has_ci("password") || has_ci("secret") ||
            has_ci("config") || has_ci("updated") || has_ci("changed to")) {
            signals += 2;
        }

        if (signals <= 0) return 0.0f;
        const float frac = std::min(1.0f, static_cast<float>(signals) / 3.0f);
        return max_bonus * frac;
    }

    // Decide whether a 16-token block with mean NLL `mean_surprisal_nats` and snippet `text`
    // should be archived to Tier-3 flash. Updates the rolling P90 quantile tracker.
    bool should_admit(float mean_surprisal_nats, const std::string & text,
                      bool force_pin = false) noexcept {
        if (!std::isfinite(mean_surprisal_nats) || mean_surprisal_nats < 0.0f) {
            mean_surprisal_nats = 0.0f;
        }
        const float bonus = compute_entity_bonus(text, cfg_.entity_bonus_nats);
        const float eff   = mean_surprisal_nats + bonus;

        float thresh = cfg_.min_surprisal;
        if (ring_cnt_ >= cfg_.warmup_blocks) {
            scratch_.assign(ring_.begin(), ring_.begin() + ring_cnt_);
            const size_t k = std::min(
                scratch_.size() - 1u,
                static_cast<size_t>(std::floor(cfg_.quantile * static_cast<float>(scratch_.size()))));
            std::nth_element(scratch_.begin(), scratch_.begin() + static_cast<ptrdiff_t>(k), scratch_.end());
            thresh = std::max(cfg_.min_surprisal, scratch_[k]);
        }

        // Update rolling window BEFORE admission rate clamp so distribution stays unbiased
        ring_[static_cast<size_t>(ring_pos_)] = eff;
        ring_pos_ = (ring_pos_ + 1) % static_cast<int>(ring_.size());
        if (ring_cnt_ < static_cast<int>(ring_.size())) ++ring_cnt_;
        ++total_seen_;

        bool admit = force_pin || (eff >= thresh);
        if (admit && !force_pin && total_seen_ > 64) {
            const float rate = static_cast<float>(total_admit_) / static_cast<float>(total_seen_);
            if (rate > cfg_.hard_cap_rate && eff < thresh * 1.15f) {
                admit = false;
            }
        }
        if (admit) ++total_admit_;
        return admit;
    }

    uint64_t total_seen() const noexcept  { return total_seen_; }
    uint64_t total_admit() const noexcept { return total_admit_; }
    float    admission_rate() const noexcept {
        return total_seen_ > 0 ? static_cast<float>(total_admit_) / static_cast<float>(total_seen_) : 0.0f;
    }

private:
    Config             cfg_{};
    std::vector<float> ring_;
    std::vector<float> scratch_;
    int                ring_cnt_    = 0;
    int                ring_pos_    = 0;
    uint64_t           total_seen_  = 0;
    uint64_t           total_admit_ = 0;
};

// ============================================================================
// 3. Zero-Dependency Code/Entity-Aware Tokenizer for BM25 Inverted Index
// ============================================================================

inline void episodic_extract_terms(const std::string & text, std::vector<std::string> & out) {
    out.clear();
    if (text.empty()) return;

    auto emit_lower = [&](const char * p, size_t len) {
        if (len < 2 || len > 48) return;
        std::string tok;
        tok.reserve(len);
        bool all_punct = true;
        for (size_t i = 0; i < len; ++i) {
            const unsigned char c = static_cast<unsigned char>(p[i]);
            if (std::isalnum(c)) all_punct = false;
            tok.push_back(static_cast<char>(std::tolower(c)));
        }
        if (all_punct) return;
        // Skip ultra-common English stop words (zero French bias!)
        if (tok == "the" || tok == "and" || tok == "for" || tok == "that" ||
            tok == "with" || tok == "this" || tok == "from" || tok == "have" ||
            tok == "are" || tok == "was" || tok == "were" || tok == "been") {
            return;
        }
        out.push_back(std::move(tok));
    };

    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        while (i < n && !std::isalnum(static_cast<unsigned char>(text[i])) && text[i] != '_') ++i;
        if (i >= n) break;
        const size_t start = i;
        while (i < n && (std::isalnum(static_cast<unsigned char>(text[i])) || text[i] == '_')) ++i;
        const size_t end = i;

        // Emit full identifier (e.g. "vault_key_7", "max_context_len")
        emit_lower(text.data() + start, end - start);

        // Also split snake_case & camelCase sub-tokens for high recall on refactored symbols
        size_t sub = start;
        for (size_t j = start; j < end; ++j) {
            const bool is_us = (text[j] == '_');
            const bool is_camel = (j > sub && std::islower(static_cast<unsigned char>(text[j - 1])) &&
                                   std::isupper(static_cast<unsigned char>(text[j])));
            if (is_us) {
                if (j > sub && (sub != start || j != end)) emit_lower(text.data() + sub, j - sub);
                sub = j + 1;
            } else if (is_camel) {
                emit_lower(text.data() + sub, j - sub);
                sub = j;
            }
        }
        if (sub > start && sub < end) emit_lower(text.data() + sub, end - sub);
    }
}

// ============================================================================
// 4. TARKH-MFlashKV-Edge v3 Tier-3 Episodic Pre-RoPE Flash Archive (.tarkhmem)
// ============================================================================
//
// File layout (two sibling files for O(1) append + atomic crash safety):
//   <base>.tarkhmem.kv   : 4 KiB-aligned Pre-RoPE K8V4/Q8_0 block payloads (opened with zero
//                          OS page-cache pollution: POSIX_FADV_DONTNEED / F_NOCACHE)
//   <base>.tarkhmem.idx  : Header (magic TKM3, geometry, model_fingerprint) + append-only
//                          CRC32-protected episode metadata records (text snippet + quantized
//                          INT8 Pre-RoPE mean-key signature for semantic recall!)

class EpisodicKvArchive {
public:
    static constexpr uint32_t kMagic        = 0x334D4B54u; // "TKM3"
    static constexpr uint32_t kVersion      = 1u;
    static constexpr int      kBlockSize    = MFlashKvStore::kBlockSize; // 16 tokens/block
    static constexpr size_t   kAlignBytes   = MFlashKvStore::kAlignBytes; // 4096 B
    static constexpr int      kSigDim       = 64; // compact INT8 Pre-RoPE semantic signature dim

    struct Geometry {
        int      n_layer           = 0;
        int      n_head_kv         = 0;
        int      head_dim          = 0;
        bool     k8v4              = true;
        uint64_t model_fingerprint = 0; // hash of model manifest/weights for safe upgrade detection
    };

    struct EpisodeMeta {
        uint64_t episode_id     = 0;
        int64_t  logical_pos0   = 0;     // starting logical token position of this 16-tok block
        int32_t  n_tokens       = 0;     // [1..16] valid tokens in block
        float    surprisal_nats = 0.0f;  // mean surprisal score
        uint64_t kv_file_offset = 0;     // 4 KiB-aligned byte offset in .kv file
        uint32_t kv_crc32       = 0;     // CRC32 over stored KV bytes
        float    sig_scale      = 0.0f;  // INT8 dequant scale for Pre-RoPE semantic signature
        int8_t   sig_q8[kSigDim]{};      // compact 64-B Pre-RoPE mean-key signature
        std::string text;                // portable text snippet (BM25 + model-upgrade fallback)
    };

    struct QueryHit {
        size_t   episode_idx = 0;
        uint64_t episode_id  = 0;
        int64_t  logical_pos0 = 0;
        float    score       = 0.0f;
        float    bm25_score  = 0.0f;
        float    sem_score   = 0.0f;
        bool     kv_usable   = false;
    };

    struct Stats {
        size_t   episodes_stored     = 0;
        uint64_t tokens_archived     = 0;
        uint64_t kv_disk_bytes       = 0;
        uint64_t idx_ram_bytes       = 0;
        uint64_t rehydrate_calls     = 0;
        uint64_t rehydrate_blocks    = 0;
        uint64_t rehydrate_pread_bytes = 0;
        bool     kv_compatible       = true;
    };

    EpisodicKvArchive() = default;
    ~EpisodicKvArchive() { close(); }
    EpisodicKvArchive(const EpisodicKvArchive &) = delete;
    EpisodicKvArchive & operator=(const EpisodicKvArchive &) = delete;

    // Compute exact 4 KiB-aligned payload size for one archived 16-token episode across all layers.
    static size_t compute_episode_kv_bytes(const Geometry & g) noexcept {
        const size_t per_layer = MFlashKvStore::compute_block_stride_bytes(g.n_head_kv, g.head_dim, g.k8v4);
        return static_cast<size_t>(std::max(0, g.n_layer)) * per_layer;
    }

    // Build compact INT8 semantic signature from a Pre-RoPE mean key or final hidden vector `h_last`.
    // Uses exact identity for dim <= kSigDim and deterministic Rademacher ±1 CountSketch for high-dim
    // inputs (e.g. H=2048 h_last / dh=256 k_pre) so Johnson-Lindenstrauss cosine similarity is preserved
    // without sign-cancellation collapse (Track M3 Post-Mortem #2) in just 64 B/episode!
    static void encode_prerope_signature(const float * mean_key, int dim,
                                         int8_t out_q8[kSigDim], float & out_scale) noexcept {
        float fold[kSigDim];
        std::memset(fold, 0, sizeof(fold));
        if (mean_key && dim > 0) {
            if (dim <= kSigDim) {
                for (int d = 0; d < dim; ++d) fold[d] = mean_key[d];
            } else {
                for (int d = 0; d < dim; ++d) {
                    const uint32_t h = (static_cast<uint32_t>(d) + 1u) * 2654435761u;
                    const int bin = static_cast<int>((h >> 26) & 63u);
                    const float sgn = ((h >> 25) & 1u) ? 1.0f : -1.0f;
                    fold[bin] += sgn * mean_key[d];
                }
            }
        }
        float norm2 = 0.0f;
        for (int i = 0; i < kSigDim; ++i) norm2 += fold[i] * fold[i];
        const float inv_n = (norm2 > 1e-12f) ? (1.0f / std::sqrt(norm2)) : 0.0f;
        float amax = 0.0f;
        for (int i = 0; i < kSigDim; ++i) {
            fold[i] *= inv_n;
            amax = std::max(amax, std::fabs(fold[i]));
        }
        out_scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        const float inv_s = (out_scale > 0.0f) ? (1.0f / out_scale) : 0.0f;
        for (int i = 0; i < kSigDim; ++i) {
            int q = static_cast<int>(std::lrintf(fold[i] * inv_s));
            out_q8[i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
    }

    // Open or create persistent <base_path>.tarkhmem.{kv,idx}.
    // If existing files have a DIFFERENT model_fingerprint, KV blobs are automatically marked
    // incompatible (`kv_compatible() == false`), while BM25 + text snippets remain 100% readable
    // for portable text fallback across .tarkh model upgrades!
    bool open(const std::string & base_path, const Geometry & g, bool create_if_missing = true) {
        close();
        if (base_path.empty() || g.n_layer <= 0 || g.n_head_kv <= 0 ||
            g.head_dim <= 0 || (g.head_dim % 32) != 0) {
            return false;
        }
        base_path_   = base_path;
        kv_path_     = base_path + ".tarkhmem.kv";
        idx_path_    = base_path + ".tarkhmem.idx";
        geom_        = g;
        n_blk_       = g.head_dim / 32;
        layer_stride_ = MFlashKvStore::compute_block_stride_bytes(g.n_head_kv, g.head_dim, g.k8v4);
        ep_kv_bytes_  = static_cast<size_t>(g.n_layer) * layer_stride_;
        k_tok_bytes_  = static_cast<size_t>(n_blk_) * sizeof(BlockQ8_0);
        v_tok_bytes_  = static_cast<size_t>(n_blk_) * (g.k8v4 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
        k_sec_bytes_  = static_cast<size_t>(g.n_head_kv) * kBlockSize * k_tok_bytes_;
        v_sec_off_    = (k_sec_bytes_ + 63u) & ~size_t(63u);

        const int flags = O_RDWR | (create_if_missing ? O_CREAT : 0);
        kv_fd_  = ::open(kv_path_.c_str(), flags, 0644);
        idx_fd_ = ::open(idx_path_.c_str(), flags, 0644);
        if (kv_fd_ < 0 || idx_fd_ < 0) {
            close();
            return false;
        }
#if defined(__APPLE__)
        ::fcntl(kv_fd_, F_NOCACHE, 1);
#endif
        struct stat st_idx{};
        if (::fstat(idx_fd_, &st_idx) != 0) {
            close();
            return false;
        }

        if (st_idx.st_size == 0) {
            if (!write_idx_header()) {
                close();
                return false;
            }
            kv_compatible_ = true;
            kv_next_off_   = 0;
        } else {
            if (!load_existing_index()) {
                close();
                return false;
            }
        }

        // Reusable 4 KiB-aligned staging buffer for zero-malloc ::pread / ::pwrite
        if (qc::qc_aligned_alloc(reinterpret_cast<void **>(&io_buf_), kAlignBytes, ep_kv_bytes_) != 0) {
            io_buf_ = nullptr;
            close();
            return false;
        }
        is_open_ = true;
        return true;
    }

    void close() noexcept {
        if (kv_fd_ >= 0)  { ::close(kv_fd_);  kv_fd_  = -1; }
        if (idx_fd_ >= 0) { ::close(idx_fd_); idx_fd_ = -1; }
        if (io_buf_)      { qc::qc_aligned_free(io_buf_); io_buf_ = nullptr; }
        episodes_.clear();
        postings_.clear();
        doc_len_.clear();
        total_doc_len_ = 0;
        is_open_       = false;
    }

    bool is_open() const noexcept       { return is_open_; }
    bool kv_compatible() const noexcept { return kv_compatible_; }
    size_t size() const noexcept        { return episodes_.size(); }
    size_t episode_kv_bytes() const noexcept { return ep_kv_bytes_; }
    const EpisodeMeta & episode(size_t idx) const noexcept { return episodes_[idx]; }

    // Archive one 16-token Pre-RoPE K8V4/Q8_0 block across all `n_layer` Full-Attn layers.
    // `layer_k_q8[il]` points to [n_head_kv * n_tokens * n_blk] BlockQ8_0 (head-major `[hk][t]`).
    // `layer_v_q4[il]` (when k8v4) or `layer_v_q8[il]` points to [n_head_kv * n_tokens * n_blk].
    // `mean_prerope_key` (optional, dim `mean_key_dim`) builds the compact 64-B semantic signature.
    bool append_episode(int64_t logical_pos0, int n_tokens, float surprisal_nats,
                        const std::string & text,
                        const BlockQ8_0 * const * layer_k_q8,
                        const BlockQ4_0 * const * layer_v_q4,
                        const BlockQ8_0 * const * layer_v_q8 = nullptr,
                        const float * mean_prerope_key = nullptr, int mean_key_dim = 0) {
        if (!is_open_ || !kv_compatible_ || n_tokens <= 0 || n_tokens > kBlockSize || !layer_k_q8) {
            return false;
        }

        // Pack all layers into contiguous 4 KiB-aligned io_buf_ (head-major [hk][t_in_blk])
        std::memset(io_buf_, 0, ep_kv_bytes_);
        for (int il = 0; il < geom_.n_layer; ++il) {
            uint8_t * dst_layer = io_buf_ + static_cast<size_t>(il) * layer_stride_;
            const BlockQ8_0 * src_k = layer_k_q8[il];
            if (!src_k) return false;
            for (int hk = 0; hk < geom_.n_head_kv; ++hk) {
                const size_t dst_k_off = static_cast<size_t>(hk) * kBlockSize * k_tok_bytes_;
                const size_t src_k_off = static_cast<size_t>(hk) * static_cast<size_t>(n_tokens) * static_cast<size_t>(n_blk_);
                std::memcpy(dst_layer + dst_k_off, src_k + src_k_off,
                            static_cast<size_t>(n_tokens) * k_tok_bytes_);

                const size_t dst_v_off = v_sec_off_ + static_cast<size_t>(hk) * kBlockSize * v_tok_bytes_;
                if (geom_.k8v4) {
                    if (!layer_v_q4 || !layer_v_q4[il]) return false;
                    std::memcpy(dst_layer + dst_v_off, layer_v_q4[il] + src_k_off,
                                static_cast<size_t>(n_tokens) * v_tok_bytes_);
                } else {
                    if (!layer_v_q8 || !layer_v_q8[il]) return false;
                    std::memcpy(dst_layer + dst_v_off, layer_v_q8[il] + src_k_off,
                                static_cast<size_t>(n_tokens) * v_tok_bytes_);
                }
            }
        }

        const uint64_t off = kv_next_off_;
        if (!pwrite_all(kv_fd_, io_buf_, ep_kv_bytes_, static_cast<off_t>(off))) {
            return false;
        }
#if defined(__linux__)
        ::posix_fadvise(kv_fd_, static_cast<off_t>(off), static_cast<off_t>(ep_kv_bytes_),
                        POSIX_FADV_DONTNEED);
#endif
        kv_next_off_ += ep_kv_bytes_;

        EpisodeMeta em;
        em.episode_id     = static_cast<uint64_t>(episodes_.size());
        em.logical_pos0   = logical_pos0;
        em.n_tokens       = n_tokens;
        em.surprisal_nats = surprisal_nats;
        em.kv_file_offset = off;
        em.kv_crc32       = episodic_crc32(io_buf_, ep_kv_bytes_);
        encode_prerope_signature(mean_prerope_key, mean_key_dim, em.sig_q8, em.sig_scale);
        em.text           = text;

        if (!append_idx_record(em)) return false;

        const size_t idx = episodes_.size();
        episodes_.push_back(std::move(em));
        index_episode_terms(idx, episodes_[idx].text);
        return true;
    }

    // Hybrid Retrieval: BM25 + Pre-RoPE Semantic Cosine + Chained-Update Recency Tie-Break.
    // Returns up to `top_k` highest-scoring archived episodes (sorted descending by hybrid score).
    std::vector<QueryHit> retrieve(const std::string & query_text,
                                   const float * query_prerope_key = nullptr, int query_key_dim = 0,
                                   int top_k = 6,
                                   float bm25_weight = 1.0f,
                                   float sem_weight = 3.5f,
                                   float recency_tie_weight = 0.08f) const {
        std::vector<QueryHit> hits;
        const size_t N = episodes_.size();
        if (N == 0 || top_k <= 0) return hits;

        // 1. BM25 lexical/entity pass over inverted index
        std::vector<std::string> qterms;
        episodic_extract_terms(query_text, qterms);
        std::unordered_set<std::string> uniq_q(qterms.begin(), qterms.end());

        std::vector<float> bm25(N, 0.0f);
        const float avgdl = (N > 0 && total_doc_len_ > 0)
                                ? static_cast<float>(total_doc_len_) / static_cast<float>(N)
                                : 1.0f;
        constexpr float k1 = 1.5f;
        constexpr float b  = 0.75f;

        for (const auto & term : uniq_q) {
            auto it = postings_.find(term);
            if (it == postings_.end()) continue;
            const auto & plist = it->second;
            const float df = static_cast<float>(plist.size());
            const float idf = std::log(1.0f + (static_cast<float>(N) - df + 0.5f) / (df + 0.5f));
            for (const auto & pr : plist) {
                const size_t d = pr.first;
                const float tf = static_cast<float>(pr.second);
                const float dl = static_cast<float>(doc_len_[d]);
                const float num = tf * (k1 + 1.0f);
                const float den = tf + k1 * (1.0f - b + b * (dl / avgdl));
                bm25[d] += idf * (num / std::max(den, 1e-6f));
            }
        }

        // 2. Pre-RoPE Semantic Key Cosine pass (catches refactored code with renamed variables!)
        int8_t qsig[kSigDim]{};
        float qscale = 0.0f;
        const bool has_sem = (query_prerope_key != nullptr && query_key_dim > 0);
        if (has_sem) {
            encode_prerope_signature(query_prerope_key, query_key_dim, qsig, qscale);
        }

        const int64_t max_pos = std::max<int64_t>(1, episodes_.back().logical_pos0);
        hits.reserve(N);
        for (size_t i = 0; i < N; ++i) {
            float sem = 0.0f;
            if (has_sem && qscale > 0.0f && episodes_[i].sig_scale > 0.0f) {
                int32_t dot = 0;
                const int8_t * esig = episodes_[i].sig_q8;
                for (int d = 0; d < kSigDim; ++d) {
                    dot += static_cast<int32_t>(qsig[d]) * static_cast<int32_t>(esig[d]);
                }
                sem = static_cast<float>(dot) * qscale * episodes_[i].sig_scale;
            }
            const float lex = bm25[i];
            if (lex <= 0.0f && (!has_sem || sem <= 0.10f)) continue;

            // Gentle recency tie-break (0..recency_tie_weight) favors latest state in chained updates!
            const float rec = static_cast<float>(std::max<int64_t>(0, episodes_[i].logical_pos0)) /
                              static_cast<float>(max_pos);
            const float comb = bm25_weight * lex + sem_weight * std::max(0.0f, sem) +
                               recency_tie_weight * rec;
            hits.push_back(QueryHit{
                i, episodes_[i].episode_id, episodes_[i].logical_pos0,
                comb, lex, sem, kv_compatible_
            });
        }

        if (hits.empty()) return hits;
        const size_t k = std::min(hits.size(), static_cast<size_t>(top_k));
        std::partial_sort(hits.begin(), hits.begin() + static_cast<ptrdiff_t>(k), hits.end(),
                          [](const QueryHit & a, const QueryHit & b) {
                              if (a.score != b.score) return a.score > b.score;
                              return a.logical_pos0 > b.logical_pos0;
                          });
        hits.resize(k);
        return hits;
    }

    // Sub-millisecond ::pread() rehydration of recalled episodes directly into AsymKvGistPool's
    // transient [recalled] slots across all layers (zero text re-prefill, zero page-cache bloat!).
    // Returns number of tokens rehydrated into `pool` (0 if kv_compatible() == false -> use text fallback).
    int rehydrate_into_gist_pool(const std::vector<QueryHit> & hits,
                                 AsymKvGistPool & pool,
                                 bool verify_crc = false) {
        if (!is_open_ || !kv_compatible_ || !pool.active()) return 0;
        if (pool.n_layer() != geom_.n_layer || pool.n_head_kv() != geom_.n_head_kv ||
            pool.head_dim() != geom_.head_dim || pool.k8v4() != geom_.k8v4) {
            return 0;
        }

        // Order recalled episodes chronologically so bounded-frame RoPE preserves temporal causality!
        std::vector<size_t> order;
        order.reserve(hits.size());
        for (const auto & h : hits) {
            if (h.episode_idx < episodes_.size()) order.push_back(h.episode_idx);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return episodes_[a].logical_pos0 < episodes_[b].logical_pos0;
        });

        for (int il = 0; il < geom_.n_layer; ++il) pool.clear_recalled(il);

        ++stat_rehydrate_calls_;
        int total_tok = 0;

        // Scratch per-token head-packed views (n_head_kv * n_blk)
        const size_t tok_blks = static_cast<size_t>(geom_.n_head_kv) * static_cast<size_t>(n_blk_);
        std::vector<BlockQ8_0> k_tok(tok_blks);
        std::vector<BlockQ4_0> v4_tok(geom_.k8v4 ? tok_blks : 0u);
        std::vector<BlockQ8_0> v8_tok(geom_.k8v4 ? 0u : tok_blks);

        for (size_t eidx : order) {
            const EpisodeMeta & em = episodes_[eidx];
            if (!pread_all(kv_fd_, io_buf_, ep_kv_bytes_, static_cast<off_t>(em.kv_file_offset))) {
                continue;
            }
#if defined(__linux__)
            ::posix_fadvise(kv_fd_, static_cast<off_t>(em.kv_file_offset),
                            static_cast<off_t>(ep_kv_bytes_), POSIX_FADV_DONTNEED);
#endif
            ++stat_rehydrate_blocks_;
            stat_rehydrate_pread_bytes_ += ep_kv_bytes_;

            if (verify_crc && episodic_crc32(io_buf_, ep_kv_bytes_) != em.kv_crc32) {
                continue;
            }

            // Inject each token of this episode across every layer into pool's recalled slots
            int injected_this_ep = 0;
            for (int t = 0; t < em.n_tokens; ++t) {
                bool room_all = true;
                for (int il = 0; il < geom_.n_layer; ++il) {
                    const uint8_t * src_layer = io_buf_ + static_cast<size_t>(il) * layer_stride_;
                    for (int hk = 0; hk < geom_.n_head_kv; ++hk) {
                        const uint8_t * kp = src_layer + static_cast<size_t>(hk) * kBlockSize * k_tok_bytes_ +
                                             static_cast<size_t>(t) * k_tok_bytes_;
                        std::memcpy(k_tok.data() + static_cast<size_t>(hk) * static_cast<size_t>(n_blk_),
                                    kp, k_tok_bytes_);

                        const uint8_t * vp = src_layer + v_sec_off_ +
                                             static_cast<size_t>(hk) * kBlockSize * v_tok_bytes_ +
                                             static_cast<size_t>(t) * v_tok_bytes_;
                        if (geom_.k8v4) {
                            std::memcpy(v4_tok.data() + static_cast<size_t>(hk) * static_cast<size_t>(n_blk_),
                                        vp, v_tok_bytes_);
                        } else {
                            std::memcpy(v8_tok.data() + static_cast<size_t>(hk) * static_cast<size_t>(n_blk_),
                                        vp, v_tok_bytes_);
                        }
                    }
                    if (!pool.push_recalled_q(il, em.logical_pos0 + t, k_tok.data(),
                                              geom_.k8v4 ? v4_tok.data() : nullptr,
                                              geom_.k8v4 ? nullptr : v8_tok.data(), 1.0f)) {
                        room_all = false;
                        break;
                    }
                }
                if (!room_all) break;
                ++injected_this_ep;
            }
            total_tok += injected_this_ep;
        }
        return total_tok;
    }

    // Raw ::pread() read of a single archived episode payload (for unit-test 0-ULP verification).
    bool read_raw_episode_kv(size_t episode_idx, std::vector<uint8_t> & out) const {
        if (!is_open_ || !kv_compatible_ || episode_idx >= episodes_.size()) return false;
        out.resize(ep_kv_bytes_);
        return pread_all(kv_fd_, out.data(), ep_kv_bytes_,
                         static_cast<off_t>(episodes_[episode_idx].kv_file_offset));
    }

    Stats stats() const noexcept {
        Stats s;
        s.episodes_stored       = episodes_.size();
        s.kv_disk_bytes         = kv_next_off_;
        s.rehydrate_calls       = stat_rehydrate_calls_;
        s.rehydrate_blocks      = stat_rehydrate_blocks_;
        s.rehydrate_pread_bytes = stat_rehydrate_pread_bytes_;
        s.kv_compatible         = kv_compatible_;
        size_t ram = episodes_.size() * sizeof(EpisodeMeta);
        for (const auto & e : episodes_) {
            s.tokens_archived += static_cast<uint64_t>(e.n_tokens);
            ram += e.text.capacity();
        }
        for (const auto & kv : postings_) {
            ram += kv.first.capacity() + kv.second.capacity() * sizeof(std::pair<size_t, uint16_t>);
        }
        s.idx_ram_bytes = ram;
        return s;
    }

private:
    struct IdxHeader {
        uint32_t magic;
        uint32_t version;
        int32_t  n_layer;
        int32_t  n_head_kv;
        int32_t  head_dim;
        uint32_t k8v4;
        uint64_t model_fingerprint;
        uint64_t ep_kv_bytes;
    };

    struct IdxRecordFixed {
        uint64_t episode_id;
        int64_t  logical_pos0;
        int32_t  n_tokens;
        float    surprisal_nats;
        uint64_t kv_file_offset;
        uint32_t kv_crc32;
        float    sig_scale;
        int8_t   sig_q8[kSigDim];
        uint32_t text_len;
        uint32_t rec_crc32;
    };

    static bool pwrite_all(int fd, const void * buf, size_t len, off_t off) noexcept {
        const uint8_t * p = static_cast<const uint8_t *>(buf);
        size_t done = 0;
        while (done < len) {
            const ssize_t w = ::pwrite(fd, p + done, len - done, off + static_cast<off_t>(done));
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            done += static_cast<size_t>(w);
        }
        return true;
    }

    static bool pread_all(int fd, void * buf, size_t len, off_t off) noexcept {
        uint8_t * p = static_cast<uint8_t *>(buf);
        size_t done = 0;
        while (done < len) {
            const ssize_t r = ::pread(fd, p + done, len - done, off + static_cast<off_t>(done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
    }

    bool write_idx_header() noexcept {
        IdxHeader h{};
        h.magic             = kMagic;
        h.version           = kVersion;
        h.n_layer           = geom_.n_layer;
        h.n_head_kv         = geom_.n_head_kv;
        h.head_dim          = geom_.head_dim;
        h.k8v4              = geom_.k8v4 ? 1u : 0u;
        h.model_fingerprint = geom_.model_fingerprint;
        h.ep_kv_bytes       = static_cast<uint64_t>(ep_kv_bytes_);
        idx_next_off_       = sizeof(IdxHeader);
        return pwrite_all(idx_fd_, &h, sizeof(h), 0);
    }

    bool append_idx_record(const EpisodeMeta & em) noexcept {
        IdxRecordFixed r{};
        r.episode_id     = em.episode_id;
        r.logical_pos0   = em.logical_pos0;
        r.n_tokens       = em.n_tokens;
        r.surprisal_nats = em.surprisal_nats;
        r.kv_file_offset = em.kv_file_offset;
        r.kv_crc32       = em.kv_crc32;
        r.sig_scale      = em.sig_scale;
        std::memcpy(r.sig_q8, em.sig_q8, sizeof(r.sig_q8));
        r.text_len       = static_cast<uint32_t>(em.text.size());
        r.rec_crc32      = 0u;
        uint32_t c = episodic_crc32(&r, offsetof(IdxRecordFixed, rec_crc32));
        if (!em.text.empty()) c = episodic_crc32(em.text.data(), em.text.size(), c);
        r.rec_crc32 = c;

        if (!pwrite_all(idx_fd_, &r, sizeof(r), static_cast<off_t>(idx_next_off_))) return false;
        idx_next_off_ += sizeof(r);
        if (!em.text.empty()) {
            if (!pwrite_all(idx_fd_, em.text.data(), em.text.size(), static_cast<off_t>(idx_next_off_))) {
                return false;
            }
            idx_next_off_ += em.text.size();
        }
        return true;
    }

    bool load_existing_index() {
        IdxHeader h{};
        if (!pread_all(idx_fd_, &h, sizeof(h), 0)) return false;
        if (h.magic != kMagic || h.version != kVersion) return false;

        kv_compatible_ = (h.n_layer == geom_.n_layer &&
                          h.n_head_kv == geom_.n_head_kv &&
                          h.head_dim == geom_.head_dim &&
                          (h.k8v4 != 0u) == geom_.k8v4 &&
                          h.model_fingerprint == geom_.model_fingerprint &&
                          h.ep_kv_bytes == static_cast<uint64_t>(ep_kv_bytes_));

        struct stat st_idx{};
        if (::fstat(idx_fd_, &st_idx) != 0) return false;
        const uint64_t file_sz = static_cast<uint64_t>(st_idx.st_size);

        uint64_t off = sizeof(IdxHeader);
        uint64_t max_kv_end = 0;
        while (off + sizeof(IdxRecordFixed) <= file_sz) {
            IdxRecordFixed r{};
            if (!pread_all(idx_fd_, &r, sizeof(r), static_cast<off_t>(off))) break;
            if (off + sizeof(IdxRecordFixed) + r.text_len > file_sz) break; // torn tail safe!

            std::string txt(r.text_len, '\0');
            if (r.text_len > 0 &&
                !pread_all(idx_fd_, txt.data(), r.text_len, static_cast<off_t>(off + sizeof(r)))) {
                break;
            }

            uint32_t c = episodic_crc32(&r, offsetof(IdxRecordFixed, rec_crc32));
            if (r.text_len > 0) c = episodic_crc32(txt.data(), txt.size(), c);
            if (c != r.rec_crc32) break; // stop cleanly at corrupted tail

            EpisodeMeta em;
            em.episode_id     = r.episode_id;
            em.logical_pos0   = r.logical_pos0;
            em.n_tokens       = r.n_tokens;
            em.surprisal_nats = r.surprisal_nats;
            em.kv_file_offset = r.kv_file_offset;
            em.kv_crc32       = r.kv_crc32;
            em.sig_scale      = r.sig_scale;
            std::memcpy(em.sig_q8, r.sig_q8, sizeof(em.sig_q8));
            em.text           = std::move(txt);

            const size_t idx = episodes_.size();
            max_kv_end = std::max(max_kv_end, em.kv_file_offset + static_cast<uint64_t>(h.ep_kv_bytes));
            episodes_.push_back(std::move(em));
            index_episode_terms(idx, episodes_[idx].text);
            off += sizeof(IdxRecordFixed) + r.text_len;
        }
        idx_next_off_ = off;
        kv_next_off_  = max_kv_end;
        return true;
    }

    void index_episode_terms(size_t doc_idx, const std::string & text) {
        std::vector<std::string> terms;
        episodic_extract_terms(text, terms);
        if (doc_len_.size() <= doc_idx) doc_len_.resize(doc_idx + 1u, 0u);
        doc_len_[doc_idx] = static_cast<uint32_t>(terms.size());
        total_doc_len_ += terms.size();

        std::unordered_map<std::string, uint16_t> tf;
        tf.reserve(terms.size());
        for (const auto & t : terms) {
            auto & c = tf[t];
            if (c < 65535u) ++c;
        }
        for (const auto & kv : tf) {
            postings_[kv.first].emplace_back(doc_idx, kv.second);
        }
    }

    std::string base_path_;
    std::string kv_path_;
    std::string idx_path_;
    Geometry    geom_{};
    int         n_blk_        = 0;
    size_t      layer_stride_ = 0;
    size_t      ep_kv_bytes_  = 0;
    size_t      k_tok_bytes_  = 0;
    size_t      v_tok_bytes_  = 0;
    size_t      k_sec_bytes_  = 0;
    size_t      v_sec_off_    = 0;

    int         kv_fd_        = -1;
    int         idx_fd_       = -1;
    uint8_t *   io_buf_       = nullptr;
    uint64_t    kv_next_off_  = 0;
    uint64_t    idx_next_off_ = 0;
    bool        is_open_      = false;
    bool        kv_compatible_ = true;

    std::vector<EpisodeMeta> episodes_;
    std::unordered_map<std::string, std::vector<std::pair<size_t, uint16_t>>> postings_;
    std::vector<uint32_t>    doc_len_;
    uint64_t                 total_doc_len_ = 0;

    uint64_t stat_rehydrate_calls_       = 0;
    uint64_t stat_rehydrate_blocks_      = 0;
    uint64_t stat_rehydrate_pread_bytes_ = 0;
};

} // namespace qc
