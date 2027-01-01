// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ruben Torney / Tarkh / quanta_core
//
// Persistent Disk KV Prefix Cache (`TKVC0001` / `.kvcache`) for fast UFS 4.0 / NVMe
// cold-restart prefix restoration with atomic writes (.tmp + rename) and bounded LRU eviction.

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace qc {

static constexpr char     kKvDiskMagic[8]        = {'T', 'K', 'V', 'C', '0', '0', '0', '1'};
static constexpr uint32_t kKvDiskVersion         = 1u;
static constexpr uint32_t kKvDiskArchQwen4       = 1u;
static constexpr uint32_t kKvDiskArchMiniCpm5    = 2u;
static constexpr size_t   kKvDiskDefaultMaxFiles = 2u;
static constexpr uint64_t kKvDiskDefaultMaxBytes = 4ULL << 30; // 4 GiB cap
static constexpr size_t   kKvDiskIoBufBytes      = 4ULL << 20; // 4 MiB sequential I/O buffer

enum KvDiskFlags : uint32_t {
    kKvFlagK8V4   = 1u << 0,
    kKvFlagBinKv  = 1u << 1,
    kKvFlagBinKvQ4 = 1u << 2,
    kKvFlagPaged  = 1u << 3,
    kKvFlagColdQ4 = 1u << 4,
    kKvFlagQsa    = 1u << 5,
    kKvFlagLogits = 1u << 6,
    kKvFlagPle    = 1u << 7,
    kKvFlagMrope  = 1u << 8,
    kKvFlagFp16   = 1u << 9,
    kKvFlagK4V4   = 1u << 10,
};

struct KvDiskHeader {
    char     magic[8];          // "TKVC0001"
    uint32_t version;           // 1
    uint32_t arch_id;           // 1=Qwen4, 2=MiniCPM5
    uint64_t model_file_size;   // exact model file byte size
    uint64_t model_fingerprint; // FNV-1a(size + first 4 KiB + last 4 KiB)
    uint64_t media_hash;        // 0 for text-only
    uint64_t tokens_hash;       // FNV-1a of cached_tokens[0..n_tokens)
    uint64_t payload_bytes;     // bytes following header + cached_tokens (0 if streaming)
    uint32_t max_ctx;           // engine max_ctx when written
    uint32_t n_tokens;          // exact cached token count (== pos)
    uint32_t rope_pos;          // RoPE pos (== n_tokens for text-only)
    uint32_t ple_hist_pos;      // PLE history ring pos (Qwen4)
    uint32_t n_layer;
    uint32_t n_full;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t n_vocab;
    uint32_t flags;             // KvDiskFlags bitmask
    uint32_t ssm_elem_bytes;    // sizeof(SsmElem): 2 or 4 on Qwen4, 0 on MiniCPM5
    uint32_t kv_ram_hot_tokens; // relevant when kKvFlagPaged && kKvFlagColdQ4
    uint32_t reserved[6];
};
static_assert(sizeof(KvDiskHeader) == 128, "KvDiskHeader must be 128 bytes");

struct KvDiskSaveResult {
    bool        ok = false;
    size_t      saved_tokens = 0;
    uint64_t    file_bytes = 0;
    double      elapsed_ms = 0.0;
    std::string path;
};

struct KvDiskRestoreResult {
    bool        ok = false;
    size_t      restored_tokens = 0;
    bool        exact_logits_restored = false;
    uint64_t    file_bytes = 0;
    double      elapsed_ms = 0.0;
    std::string path;
};

inline uint64_t kv_disk_fnv1a(const void * data, size_t nbytes,
                              uint64_t seed = 14695981039346656037ULL) noexcept {
    uint64_t h = seed;
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t kv_disk_hash_tokens(const int32_t * ids, size_t n) noexcept {
    if (!ids || n == 0) return 0ULL;
    return kv_disk_fnv1a(ids, n * sizeof(int32_t));
}

inline bool kv_disk_compute_model_fingerprint_fd(int fd,
                                                 uint64_t & out_size,
                                                 uint64_t & out_hash) noexcept {
    out_size = 0;
    out_hash = 0;
    if (fd < 0) return false;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) return false;
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    uint8_t buf[4096];
    uint64_t h = kv_disk_fnv1a(&fsz, sizeof(fsz));
    const size_t head_n = static_cast<size_t>(std::min<uint64_t>(fsz, sizeof(buf)));
    ssize_t r0 = ::pread(fd, buf, head_n, 0);
    if (r0 > 0) h = kv_disk_fnv1a(buf, static_cast<size_t>(r0), h);
    if (fsz > sizeof(buf)) {
        const off_t tail_off = static_cast<off_t>(fsz - sizeof(buf));
        ssize_t r1 = ::pread(fd, buf, sizeof(buf), tail_off);
        if (r1 > 0) h = kv_disk_fnv1a(buf, static_cast<size_t>(r1), h);
    }
    out_size = fsz;
    out_hash = h ? h : 1ULL;
    return true;
}

inline bool kv_disk_compute_model_fingerprint(const std::string & path,
                                              uint64_t & out_size,
                                              uint64_t & out_hash) noexcept {
    out_size = 0;
    out_hash = 0;
    if (path.empty()) return false;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    const bool ok = kv_disk_compute_model_fingerprint_fd(fd, out_size, out_hash);
    ::close(fd);
    return ok;
}

inline size_t kv_disk_min_tokens() noexcept {
    if (const char * env = std::getenv("QUANTA_KV_CACHE_MIN_TOKENS")) {
        const long v = std::atol(env);
        if (v >= 16) return static_cast<size_t>(v);
    }
    return 512u;
}

inline std::string kv_disk_env_dir() {
    const char * env = std::getenv("QUANTA_KV_CACHE_DIR");
    return (env && env[0] != '\0') ? std::string(env) : std::string{};
}

inline bool kv_disk_mkdir_p(const std::string & dir) {
    if (dir.empty()) return false;
    struct stat st {};
    if (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
    std::string cur;
    cur.reserve(dir.size());
    for (size_t i = 0; i < dir.size(); ++i) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' && cur.size() > 1) {
            ::mkdir(cur.c_str(), 0755);
        }
    }
    if (::mkdir(dir.c_str(), 0755) == 0) return true;
    return (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
}

inline bool kv_disk_ends_with(const std::string & s, const char * suf) noexcept {
    const size_t sl = std::strlen(suf);
    return s.size() >= sl && std::memcmp(s.data() + s.size() - sl, suf, sl) == 0;
}

inline std::string kv_disk_make_path(const std::string & dir,
                                     uint32_t arch_id,
                                     uint64_t fp_hash,
                                     uint32_t n_tokens,
                                     uint64_t tok_hash) {
    char name[128];
    std::snprintf(name, sizeof(name), "tkvc_a%u_%016llx_n%u_%016llx.kvcache",
                  arch_id,
                  static_cast<unsigned long long>(fp_hash),
                  n_tokens,
                  static_cast<unsigned long long>(tok_hash));
    if (!dir.empty() && dir.back() == '/') return dir + name;
    return dir + "/" + name;
}

inline void kv_disk_touch(const std::string & path) noexcept {
    if (path.empty()) return;
    ::utimes(path.c_str(), nullptr);
}

inline void kv_disk_prune_lru(const std::string & dir,
                              size_t max_files = kKvDiskDefaultMaxFiles,
                              uint64_t max_bytes = kKvDiskDefaultMaxBytes,
                              const std::string & keep_path = "") {
    if (dir.empty()) return;
    DIR * dp = ::opendir(dir.c_str());
    if (!dp) return;
    struct Entry {
        std::string path;
        uint64_t bytes = 0;
        int64_t mtime_ns = 0;
        bool pinned = false;
    };
    std::vector<Entry> files;
    const time_t now_s = std::time(nullptr);
    while (struct dirent * ent = ::readdir(dp)) {
        const std::string name = ent->d_name;
        if (name == "." || name == "..") continue;
        const std::string full = (!dir.empty() && dir.back() == '/') ? (dir + name) : (dir + "/" + name);
        struct stat st {};
        if (::stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
        // Clean up abandoned .kvcache.tmp.* files older than 1 hour
        if (name.find(".kvcache.tmp.") != std::string::npos) {
            if (now_s > st.st_mtime + 3600) ::unlink(full.c_str());
            continue;
        }
        if (!kv_disk_ends_with(name, ".kvcache")) continue;
        Entry e;
        e.path = full;
        e.bytes = static_cast<uint64_t>(st.st_size);
#if defined(__APPLE__)
        e.mtime_ns = static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL +
                     static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
        e.mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
                     static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
        e.pinned = (!keep_path.empty() && full == keep_path);
        files.push_back(std::move(e));
    }
    ::closedir(dp);

    std::sort(files.begin(), files.end(), [](const Entry & a, const Entry & b) {
        if (a.pinned != b.pinned) return a.pinned;
        return a.mtime_ns > b.mtime_ns;
    });

    size_t kept_count = 0;
    uint64_t kept_bytes = 0;
    for (const auto & e : files) {
        const bool must_keep = e.pinned && (kept_count == 0);
        if (must_keep || (kept_count < max_files && kept_bytes + e.bytes <= max_bytes)) {
            ++kept_count;
            kept_bytes += e.bytes;
        } else {
            ::unlink(e.path.c_str());
        }
    }
}

struct KvDiskCandidate {
    std::string path;
    KvDiskHeader hdr {};
    size_t matched_tokens = 0;
    uint64_t file_bytes = 0;
    std::vector<int32_t> saved_tokens;
};

// Inspects only headers + token arrays of *.kvcache files in `dir` to find the longest
// valid prefix match (>= min_tokens and strictly > min_beat_ram) matching `expect`.
inline bool kv_disk_find_best_candidate(const std::string & dir,
                                        const KvDiskHeader & expect,
                                        uint32_t cur_max_ctx,
                                        const std::vector<int32_t> & prompt_ids,
                                        size_t min_tokens,
                                        size_t min_beat_ram,
                                        bool require_full_checkpoint_match,
                                        KvDiskCandidate & out) {
    out = {};
    if (dir.empty() || prompt_ids.size() < min_tokens) return false;
    DIR * dp = ::opendir(dir.c_str());
    if (!dp) return false;

    const uint32_t cfg_mask =
        kKvFlagK8V4 | kKvFlagK4V4 | kKvFlagBinKv | kKvFlagBinKvQ4 | kKvFlagPaged |
        kKvFlagColdQ4 | kKvFlagQsa | kKvFlagPle | kKvFlagFp16;
    const uint32_t expect_cfg = expect.flags & cfg_mask;

    bool found = false;
    while (struct dirent * ent = ::readdir(dp)) {
        const std::string name = ent->d_name;
        if (!kv_disk_ends_with(name, ".kvcache")) continue;
        const std::string full = (!dir.empty() && dir.back() == '/') ? (dir + name) : (dir + "/" + name);
        struct stat st {};
        if (::stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (static_cast<size_t>(st.st_size) < sizeof(KvDiskHeader)) continue;

        FILE * fp = std::fopen(full.c_str(), "rb");
        if (!fp) continue;
        KvDiskHeader h {};
        const bool hdr_ok = (std::fread(&h, sizeof(h), 1, fp) == 1);
        if (!hdr_ok ||
            std::memcmp(h.magic, kKvDiskMagic, 8) != 0 ||
            h.version != kKvDiskVersion ||
            h.arch_id != expect.arch_id ||
            h.model_file_size != expect.model_file_size ||
            h.model_fingerprint != expect.model_fingerprint ||
            h.media_hash != expect.media_hash ||
            h.n_layer != expect.n_layer ||
            h.n_full != expect.n_full ||
            h.n_head_kv != expect.n_head_kv ||
            h.head_dim != expect.head_dim ||
            h.n_vocab != expect.n_vocab ||
            h.ssm_elem_bytes != expect.ssm_elem_bytes ||
            (h.flags & cfg_mask) != expect_cfg ||
            h.n_tokens == 0 ||
            h.n_tokens > cur_max_ctx) {
            std::fclose(fp);
            continue;
        }
        if ((h.flags & kKvFlagPaged) && (h.flags & kKvFlagColdQ4) &&
            h.kv_ram_hot_tokens != expect.kv_ram_hot_tokens) {
            std::fclose(fp);
            continue;
        }
        if (require_full_checkpoint_match && h.n_tokens > prompt_ids.size()) {
            std::fclose(fp);
            continue;
        }
        if (h.n_tokens < min_tokens || h.n_tokens <= min_beat_ram) {
            std::fclose(fp);
            continue;
        }
        if (found && h.n_tokens < out.matched_tokens) {
            std::fclose(fp);
            continue;
        }

        std::vector<int32_t> toks(static_cast<size_t>(h.n_tokens));
        const bool toks_ok = (std::fread(toks.data(), sizeof(int32_t), toks.size(), fp) == toks.size());
        std::fclose(fp);
        if (!toks_ok) continue;
        if (kv_disk_hash_tokens(toks.data(), toks.size()) != h.tokens_hash) continue;

        const size_t lim = std::min(toks.size(), prompt_ids.size());
        size_t lcp = 0;
        while (lcp < lim && toks[lcp] == prompt_ids[lcp]) ++lcp;

        if (require_full_checkpoint_match) {
            if (lcp != toks.size()) continue;
        } else {
            if (lcp < min_tokens) continue;
        }
        if (lcp <= min_beat_ram) continue;

        if (!found || lcp > out.matched_tokens) {
            found = true;
            out.path = full;
            out.hdr = h;
            out.matched_tokens = lcp;
            out.file_bytes = static_cast<uint64_t>(st.st_size);
            out.saved_tokens = std::move(toks);
        }
    }
    ::closedir(dp);
    return found;
}

inline void kv_disk_advise_sequential(FILE * fp) noexcept {
#if defined(__linux__) || defined(__ANDROID__)
    if (fp) {
        const int fd = ::fileno(fp);
        if (fd >= 0) ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
#else
    (void)fp;
#endif
}

} // namespace qc
