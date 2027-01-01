// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once
#include "win_compat.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <unordered_map>
#include <vector>

namespace qc {

enum class TensorType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    IQ1_M   = 29,
    BF16    = 30,
    MXFP4   = 39,
    NVFP4   = 40,
    Q1_0    = 41,
    Q2_0    = 42,
    IQ1_XS  = 64,
    IQ1_XXS = 65,
};

inline size_t type_block_size(TensorType t) {
    switch (t) {
        case TensorType::F32: case TensorType::F16: case TensorType::BF16:
        case TensorType::I8: case TensorType::I16: case TensorType::I32: case TensorType::I64: return 1;
        case TensorType::Q4_0: case TensorType::Q8_0: case TensorType::MXFP4: return 32;
        case TensorType::Q2_0: case TensorType::NVFP4: return 64;
        case TensorType::Q1_0: return 128;
        case TensorType::Q2_K: case TensorType::Q3_K: case TensorType::Q4_K:
        case TensorType::Q5_K: case TensorType::Q6_K: case TensorType::Q8_K:
        case TensorType::IQ2_XXS: case TensorType::IQ2_XS: case TensorType::IQ1_S:
        case TensorType::IQ1_M: case TensorType::IQ1_XS: case TensorType::IQ1_XXS: return 256;
        default: return 1;
    }
}

inline size_t type_block_bytes(TensorType t) {
    switch (t) {
        case TensorType::F32:     return 4;
        case TensorType::F16:     return 2;
        case TensorType::BF16:    return 2;
        case TensorType::I8:      return 1;
        case TensorType::I16:     return 2;
        case TensorType::I32:     return 4;
        case TensorType::I64:     return 8;
        case TensorType::Q4_0:    return 18;
        case TensorType::Q8_0:    return 34;
        case TensorType::Q1_0:    return 18;
        case TensorType::Q2_0:    return 18;
        case TensorType::NVFP4:   return 36;
        case TensorType::Q2_K:    return 84;
        case TensorType::Q3_K:    return 110;
        case TensorType::Q4_K:    return 144;
        case TensorType::Q5_K:    return 176;
        case TensorType::Q6_K:    return 210;
        case TensorType::Q8_K:    return 292;
        case TensorType::IQ2_XXS: return 66;
        case TensorType::IQ2_XS:  return 74;
        case TensorType::IQ1_S:   return 50;
        case TensorType::IQ1_M:   return 56;
        case TensorType::IQ1_XS:  return 46;
        case TensorType::IQ1_XXS: return 42;
        default: return 0;
    }
}

struct TensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    TensorType type = TensorType::F32;
    uint64_t offset = 0;
    const uint8_t * data = nullptr;

    size_t row_bytes() const {
        const size_t bs = type_block_size(type);
        const size_t bb = type_block_bytes(type);
        return (ne[0] / bs) * bb;
    }
    size_t slice_bytes() const { return row_bytes() * ne[1]; }
    size_t total_bytes() const { return slice_bytes() * ne[2] * ne[3]; }
};

struct GgufValue {
    uint32_t vtype = 0;
    int64_t i64 = 0;
    uint64_t u64 = 0;
    double f64 = 0.0;
    bool b = false;
    std::string str;
    std::vector<int64_t> arr_i;
    std::vector<float> arr_f;
    std::vector<bool> arr_b;
    std::vector<std::string> arr_s;
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile() { close(); }
    GgufFile(const GgufFile &) = delete;
    GgufFile & operator=(const GgufFile &) = delete;

    void open(const std::string & path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("cannot open GGUF: " + path);
        struct stat st {};
        if (::fstat(fd_, &st) != 0) throw std::runtime_error("fstat failed");
        file_size_ = static_cast<size_t>(st.st_size);
        base_ = static_cast<uint8_t *>(::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (base_ == MAP_FAILED) {
            base_ = nullptr;
            throw std::runtime_error("mmap failed");
        }
        parse();
    }

    void close() {
        if (base_) {
            ::munmap(base_, file_size_);
            base_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        file_size_ = 0;
        kv_.clear();
        tensors_.clear();
    }

    const TensorInfo * find(const std::string & name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }

    const TensorInfo & require(const std::string & name) const {
        const auto * t = find(name);
        if (!t) throw std::runtime_error("missing tensor: " + name);
        return *t;
    }

    uint32_t get_u32(const std::string & k, uint32_t def = 0) const {
        auto it = kv_.find(k);
        if (it == kv_.end()) return def;
        return static_cast<uint32_t>(it->second.u64 ? it->second.u64 : it->second.i64);
    }

    float get_f32(const std::string & k, float def = 0.0f) const {
        auto it = kv_.find(k);
        return it == kv_.end() ? def : static_cast<float>(it->second.f64);
    }

    std::string get_str(const std::string & k, const std::string & def = "") const {
        auto it = kv_.find(k);
        return it == kv_.end() ? def : it->second.str;
    }

    bool get_bool(const std::string & k, bool def = false) const {
        auto it = kv_.find(k);
        if (it == kv_.end()) return def;
        return it->second.b || it->second.u64 != 0 || it->second.i64 != 0;
    }

    const GgufValue * get_kv(const std::string & k) const {
        auto it = kv_.find(k);
        return it == kv_.end() ? nullptr : &it->second;
    }

    const std::unordered_map<std::string, TensorInfo> & tensors() const { return tensors_; }
    size_t file_size() const { return file_size_; }
    int fd() const { return fd_; }
    size_t tensor_file_offset(const TensorInfo & t) const { return data_offset_ + t.offset; }

    // Wave 9: Zero-RAM In-Place Pre-Packed TileQ4_0_4r GGUF Footer (32 bytes at EOF, 100% bijective!)
    struct PrepackFooter {
        char magic[8];        // "Q4PACK4R"
        uint32_t version;     // 1
        uint32_t n_tensors;   // repacked dense Q4_0 tensor count
        uint64_t orig_size;   // original GGUF byte size before footer
        uint64_t magic_tail;  // 0x51345041434B3452ull
    };
    static_assert(sizeof(PrepackFooter) == 32);

    bool has_prepacked_q4_4r() const {
        if (!base_ || file_size_ < sizeof(PrepackFooter)) return false;
        PrepackFooter ft {};
        std::memcpy(&ft, base_ + file_size_ - sizeof(PrepackFooter), sizeof(PrepackFooter));
        return std::memcmp(ft.magic, "Q4PACK4R", 8) == 0 &&
               ft.version == 1 &&
               ft.magic_tail == 0x51345041434B3452ull &&
               ft.orig_size + sizeof(PrepackFooter) == file_size_;
    }

    static bool is_prepack_q4_4r_target(const std::string & name, const TensorInfo & t) {
        if (t.type != TensorType::Q4_0 || t.n_dims != 2) return false;
        if (t.ne[1] < 4 || (t.ne[1] & 3u) != 0 || (t.ne[0] & 31u) != 0) return false;
        if (name == "token_embd.weight" || name == "output.weight" || name == "per_layer_token_embd.weight") return false;
        if (name.find("_exps.") != std::string::npos) return false;
        return true;
    }

    void drop_tensor_page_cache(const TensorInfo & t) const {
        if (!t.data || !base_) return;
        const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        const uintptr_t raw_start = reinterpret_cast<uintptr_t>(t.data);
        const uintptr_t raw_end = raw_start + t.total_bytes();
        const uintptr_t a_start = (raw_start + ps - 1) & ~(ps - 1);
        const uintptr_t a_end = raw_end & ~(ps - 1);
        if (a_end > a_start) {
            const size_t len = a_end - a_start;
            ::madvise(reinterpret_cast<void *>(a_start), len, MADV_DONTNEED);
#if !defined(__APPLE__)
            if (fd_ >= 0) {
                const off_t foff = static_cast<off_t>(a_start - reinterpret_cast<uintptr_t>(base_));
                ::posix_fadvise(fd_, foff, static_cast<off_t>(len), POSIX_FADV_DONTNEED);
            }
#endif
        }
    }

    // Advise OS page cache: prefault dense weights, disable readahead on random MoE experts,
    // enable THP (MADV_HUGEPAGE) on Linux/Pi5 to cut TLB misses, and optionally mlock() the model in RAM.
    void advise_inkling_memory(bool prefault_dense = true, bool lock_ram = false) const {
#if defined(MADV_HUGEPAGE) && !defined(__ANDROID__)
        // Enable THP on Linux desktop/SBC (e.g. Raspberry Pi 5 16 GB) to cut TLB misses;
        // avoid on Android where 2 MiB file-THP faults amplify random MoE page-cache pressure!
        if (base_ && file_size_ > 0) {
            ::madvise(base_, file_size_, MADV_HUGEPAGE);
        }
#endif
        const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        for (const auto & [name, t] : tensors_) {
            if (!t.data) continue;
            const uintptr_t raw_start = reinterpret_cast<uintptr_t>(t.data);
            const uintptr_t aligned_start = raw_start & ~(ps - 1);
            const uintptr_t raw_end = raw_start + t.total_bytes();
            const uintptr_t aligned_end = (raw_end + ps - 1) & ~(ps - 1);
            const size_t len = aligned_end - aligned_start;
            const bool is_expert = name.find("_exps.") != std::string::npos;
            const bool is_embd = (name == "token_embd.weight");
            const bool is_large_head = (name == "output.weight" && len > (64ull << 20));
            const bool is_ple = (name == "per_layer_token_embd.weight");
            if (is_ple) {
                // TENSOR_READ_LAZY flash table: ZERO page-cache bloat, read on-demand via pread()!
                ::madvise(reinterpret_cast<void *>(aligned_start), len, MADV_RANDOM);
                ::madvise(reinterpret_cast<void *>(aligned_start), len, MADV_DONTNEED);
#if !defined(__APPLE__)
                if (fd_ >= 0) {
                    const off_t foff = static_cast<off_t>(aligned_start - reinterpret_cast<uintptr_t>(base_));
                    ::posix_fadvise(fd_, foff, static_cast<off_t>(len), POSIX_FADV_RANDOM);
                    ::posix_fadvise(fd_, foff, static_cast<off_t>(len), POSIX_FADV_DONTNEED);
                }
#endif
            } else if (is_expert || is_embd) {
                ::madvise(reinterpret_cast<void *>(aligned_start), len, MADV_RANDOM);
            } else if (is_large_head) {
                // Only prefault the hot 64K prefix of huge 248K lm_head (covers code + Latin/EU); keep 200 MiB cold tail lazy!
                const size_t hot_bytes = std::min(len, static_cast<size_t>(65536) * t.row_bytes());
                if (prefault_dense && hot_bytes > 0) {
                    ::madvise(reinterpret_cast<void *>(aligned_start), hot_bytes, MADV_WILLNEED);
                }
                if (len > hot_bytes + ps) {
                    const uintptr_t tail_start = (aligned_start + hot_bytes + ps - 1) & ~(ps - 1);
                    if (aligned_end > tail_start) {
                        ::madvise(reinterpret_cast<void *>(tail_start), aligned_end - tail_start, MADV_RANDOM);
                    }
                }
            } else if (prefault_dense) {
                ::madvise(reinterpret_cast<void *>(aligned_start), len, MADV_WILLNEED);
            }
        }
        if (lock_ram && base_ && file_size_ > 0) {
            if (::mlock(base_, file_size_) != 0) {
                std::fprintf(stderr, "WARN: mlock(%.2f GiB) failed (check ulimit -l / CAP_IPC_LOCK); continuing with mmap.\n",
                             file_size_ / 1073741824.0);
            } else {
                std::fprintf(stderr, "quanta_core locked %.2f GiB model weights in RAM (mlock).\n",
                             file_size_ / 1073741824.0);
            }
        }
    }

private:
    int fd_ = -1;
    uint8_t * base_ = nullptr;
    size_t file_size_ = 0;
    size_t data_offset_ = 0;
    std::unordered_map<std::string, GgufValue> kv_;
    std::unordered_map<std::string, TensorInfo> tensors_;

    struct Cursor {
        const uint8_t * p;
        const uint8_t * end;
        template <typename T>
        T read() {
            if (p + sizeof(T) > end) throw std::runtime_error("unexpected GGUF EOF");
            T v;
            std::memcpy(&v, p, sizeof(T));
            p += sizeof(T);
            return v;
        }
        std::string read_str() {
            uint64_t n = read<uint64_t>();
            if (p + n > end) throw std::runtime_error("unexpected GGUF string EOF");
            std::string s(reinterpret_cast<const char *>(p), static_cast<size_t>(n));
            p += n;
            return s;
        }
    };

    static void read_val(Cursor & c, uint32_t vt, GgufValue & out, bool keep_strings) {
        out.vtype = vt;
        switch (vt) {
            case 0: out.u64 = c.read<uint8_t>(); break;
            case 1: out.i64 = c.read<int8_t>(); break;
            case 2: out.u64 = c.read<uint16_t>(); break;
            case 3: out.i64 = c.read<int16_t>(); break;
            case 4: out.u64 = c.read<uint32_t>(); break;
            case 5: out.i64 = c.read<int32_t>(); break;
            case 6: out.f64 = c.read<float>(); break;
            case 7: out.b = c.read<uint8_t>() != 0; break;
            case 8: out.str = c.read_str(); break;
            case 10: out.u64 = c.read<uint64_t>(); break;
            case 11: out.i64 = c.read<int64_t>(); break;
            case 12: out.f64 = c.read<double>(); break;
            case 9: {
                uint32_t et = c.read<uint32_t>();
                uint64_t cnt = c.read<uint64_t>();
                if (et == 7) out.arr_b.reserve(cnt);
                else if (et == 4 || et == 5 || et == 10 || et == 11) out.arr_i.reserve(cnt);
                else if (et == 6 || et == 12) out.arr_f.reserve(cnt);
                else if (et == 8 && keep_strings) out.arr_s.reserve(cnt);
                for (uint64_t i = 0; i < cnt; ++i) {
                    GgufValue tmp;
                    read_val(c, et, tmp, false);
                    if (et == 7) out.arr_b.push_back(tmp.b);
                    else if (et == 4 || et == 10) out.arr_i.push_back(static_cast<int64_t>(tmp.u64));
                    else if (et == 5 || et == 11) out.arr_i.push_back(tmp.i64);
                    else if (et == 6 || et == 12) out.arr_f.push_back(static_cast<float>(tmp.f64));
                    else if (et == 8 && keep_strings) out.arr_s.push_back(std::move(tmp.str));
                }
                break;
            }
            default:
                throw std::runtime_error("unsupported GGUF value type: " + std::to_string(vt));
        }
    }

    void parse() {
        Cursor c{base_, base_ + file_size_};
        if (file_size_ < 24 || std::memcmp(c.p, "GGUF", 4) != 0) {
            throw std::runtime_error("invalid GGUF magic");
        }
        c.p += 4;
        uint32_t version = c.read<uint32_t>();
        if (version < 2 || version > 3) throw std::runtime_error("unsupported GGUF version");
        uint64_t n_tensors = c.read<uint64_t>();
        uint64_t n_kv = c.read<uint64_t>();

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = c.read_str();
            uint32_t vt = c.read<uint32_t>();
            GgufValue val;
            bool keep_str_arr = (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges");
            read_val(c, vt, val, keep_str_arr);
            kv_.emplace(std::move(key), std::move(val));
        }

        std::vector<TensorInfo> list;
        list.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo t;
            t.name = c.read_str();
            t.n_dims = c.read<uint32_t>();
            for (uint32_t d = 0; d < t.n_dims; ++d) t.ne[d] = c.read<uint64_t>();
            t.type = static_cast<TensorType>(c.read<uint32_t>());
            t.offset = c.read<uint64_t>();
            list.push_back(std::move(t));
        }

        const uint64_t align = get_u32("general.alignment", 32);
        const size_t pos = static_cast<size_t>(c.p - base_);
        data_offset_ = ((pos + align - 1) / align) * align;

        for (auto & t : list) {
            t.data = base_ + data_offset_ + t.offset;
            tensors_.emplace(t.name, std::move(t));
        }
    }
};

// ============================================================================
// Android / Linux RAM Reservation Helpers (Zero-Root Anti-Eviction!)
// Pins hot dense weights in RssAnon (posix_memalign) and evicts duplicate
// file-backed mmap pages so kswapd cannot evict weights as cheap page cache,
// while enforcing a safe MemAvailable floor (>= 1100 MiB) so Android lmkd
// evicts idle background apps instead of OOM-killing Tarkh.
// ============================================================================
inline int64_t read_linux_mem_field_mib(const char * key_prefix) {
#if defined(__linux__) || defined(__ANDROID__)
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    const size_t klen = std::strlen(key_prefix);
    int64_t val_mib = -1;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, key_prefix, klen) == 0) {
            long long kb = 0;
            if (std::sscanf(line + klen, "%lld", &kb) == 1) {
                val_mib = static_cast<int64_t>(kb / 1024);
            }
            break;
        }
    }
    std::fclose(f);
    return val_mib;
#elif defined(_WIN32)
    uint64_t tot_b = 0, avail_b = 0;
    if (!qc::win_read_mem_bytes(tot_b, avail_b)) return -1;
    if (std::strcmp(key_prefix, "MemTotal:") == 0) {
        return static_cast<int64_t>(tot_b / (1024ULL * 1024ULL));
    }
    if (std::strcmp(key_prefix, "MemAvailable:") == 0 || std::strcmp(key_prefix, "MemFree:") == 0) {
        return static_cast<int64_t>(avail_b / (1024ULL * 1024ULL));
    }
    return -1;
#else
    (void)key_prefix;
    return -1;
#endif
}

inline int64_t read_linux_mem_avail_mib() { return read_linux_mem_field_mib("MemAvailable:"); }
inline int64_t read_linux_mem_total_mib() { return read_linux_mem_field_mib("MemTotal:"); }
inline int64_t read_linux_mem_free_mib()  { return read_linux_mem_field_mib("MemFree:"); }

inline int64_t read_linux_mem_total_mib_cached() {
    static const int64_t kTot = read_linux_mem_total_mib();
    return kTot;
}

inline int64_t read_linux_self_rss_mib() {
#if defined(__linux__) || defined(__ANDROID__)
    FILE * f = std::fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    int64_t val_mib = -1;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "VmRSS:", 6) == 0) {
            long long kb = 0;
            if (std::sscanf(line + 6, "%lld", &kb) == 1) {
                val_mib = static_cast<int64_t>(kb / 1024);
            }
            break;
        }
    }
    std::fclose(f);
    return val_mib;
#elif defined(_WIN32)
    return static_cast<int64_t>(qc::win_read_process_rss_mib());
#else
    return -1;
#endif
}

inline void evict_mmap_range(const GgufFile & gguf, const TensorInfo * t) {
    if (!t || !t->data) return;
    const size_t nbytes = t->total_bytes();
    if (nbytes == 0) return;
    const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t p0 = reinterpret_cast<uintptr_t>(t->data);
    const uintptr_t p1 = p0 + nbytes;
    const uintptr_t a0 = (p0 + ps - 1u) & ~(ps - 1u);
    const uintptr_t a1 = p1 & ~(ps - 1u);
    if (a1 > a0) {
        const size_t clen = a1 - a0;
        ::madvise(reinterpret_cast<void *>(a0), clen, MADV_RANDOM);
        ::madvise(reinterpret_cast<void *>(a0), clen, MADV_DONTNEED);
#if !defined(__APPLE__)
        if (gguf.fd() >= 0) {
            const off_t foff = static_cast<off_t>(gguf.tensor_file_offset(*t) + (a0 - p0));
            ::posix_fadvise(gguf.fd(), foff, static_cast<off_t>(clen), POSIX_FADV_DONTNEED);
        }
#else
        (void)gguf;
#endif
    }
}

class RssAnonPinArena {
public:
    RssAnonPinArena() { infos_.reserve(2048); }
    ~RssAnonPinArena() { release_all(); }
    RssAnonPinArena(const RssAnonPinArena &) = delete;
    RssAnonPinArena & operator=(const RssAnonPinArena &) = delete;

    void release_all() {
        for (void * p : bufs_) qc::qc_aligned_free(p);
        bufs_.clear();
        infos_.clear();
        pinned_bytes_ = 0;
    }

    using ExtAllocFn = void * (*)(void * ctx, size_t nbytes, size_t align, size_t hint_remaining);

    // Copies `ptr` into 64B-aligned non-swappable Vulkan KGSL UMA (via optional ext_alloc) or RssAnon
    // and immediately evicts its mmap pages.
    // Returns false if budget or the safe MemAvailable floor would be breached.
    bool pin_tensor(const GgufFile & gguf, const TensorInfo * & ptr,
                    size_t max_bytes, int64_t min_avail_mib = 1100,
                    ExtAllocFn ext_alloc = nullptr, void * ext_ctx = nullptr,
                    size_t ext_hint_bytes = 128ULL * 1024 * 1024) {
        if (!ptr || !ptr->data) return false;
        const size_t nb = ptr->total_bytes();
        if (nb == 0 || pinned_bytes_ + nb > max_bytes) return false;
        if (infos_.size() >= infos_.capacity()) return false; // keep TensorInfo* pointers stable!

        void * buf = nullptr;
        bool owned_externally = false;
        if (ext_alloc) {
            buf = ext_alloc(ext_ctx, nb, 64, ext_hint_bytes);
            if (buf) owned_externally = true;
        }
        if (!buf) {
            const int64_t avail = read_linux_mem_avail_mib();
            const int64_t nb_mib = static_cast<int64_t>((nb + 1048575u) / 1048576u);
            if (avail >= 0 && (avail - nb_mib) < min_avail_mib) return false;
            if (qc::qc_aligned_alloc(&buf, 64, nb) != 0 || !buf) return false;
        }
        std::memcpy(buf, ptr->data, nb);
        evict_mmap_range(gguf, ptr);

        TensorInfo copy = *ptr;
        copy.data = static_cast<const uint8_t *>(buf);
        infos_.push_back(std::move(copy));
        if (!owned_externally) bufs_.push_back(buf);
        ptr = &infos_.back();
        pinned_bytes_ += nb;
        return true;
    }

    // Wave 15 (P0-3): Pin ONLY a contiguous row slice [r0, r1) of a 2D tensor (e.g., Hot-64K/32K of 398 MiB output.weight!)
    // Saves +293..345 MiB locked RAM while preserving 100% bit-exact 0-ULP logits!
    const TensorInfo * pin_tensor_rows(const GgufFile & gguf, const TensorInfo * src, int r0, int r1,
                                       size_t max_bytes, int64_t min_avail_mib = 1100,
                                       ExtAllocFn ext_alloc = nullptr, void * ext_ctx = nullptr,
                                       size_t ext_hint_bytes = 128ULL * 1024 * 1024, bool evict_full_mmap = false) {
        if (!src || !src->data || r0 < 0 || r1 <= r0 || r1 > static_cast<int>(src->ne[1])) return nullptr;
        const size_t rs = src->row_bytes();
        const size_t nb = static_cast<size_t>(r1 - r0) * rs;
        if (nb == 0 || pinned_bytes_ + nb > max_bytes) return nullptr;
        if (infos_.size() >= infos_.capacity()) return nullptr;

        void * buf = nullptr;
        bool owned_externally = false;
        if (ext_alloc) {
            buf = ext_alloc(ext_ctx, nb, 64, ext_hint_bytes);
            if (buf) owned_externally = true;
        }
        if (!buf) {
            const int64_t avail = read_linux_mem_avail_mib();
            const int64_t nb_mib = static_cast<int64_t>((nb + 1048575u) / 1048576u);
            if (avail >= 0 && (avail - nb_mib) < min_avail_mib) return nullptr;
            if (qc::qc_aligned_alloc(&buf, 64, nb) != 0 || !buf) return nullptr;
        }
        std::memcpy(buf, src->data + static_cast<size_t>(r0) * rs, nb);
        if (evict_full_mmap) evict_mmap_range(gguf, src);

        TensorInfo copy = *src;
        copy.ne[1] = static_cast<uint64_t>(r1 - r0);
        copy.data = static_cast<const uint8_t *>(buf);
        infos_.push_back(std::move(copy));
        if (!owned_externally) bufs_.push_back(buf);
        pinned_bytes_ += nb;
        return &infos_.back();
    }

    // Wave 15 (P0-3): Allocate a pinned buffer with custom TensorInfo metadata (e.g., F32 -> Q8_0 compacted router!)
    uint8_t * alloc_pinned_tensor(const TensorInfo & meta, size_t nb, const TensorInfo * & out_ptr,
                                  size_t max_bytes, int64_t min_avail_mib = 1100,
                                  ExtAllocFn ext_alloc = nullptr, void * ext_ctx = nullptr,
                                  size_t ext_hint_bytes = 64ULL * 1024 * 1024) {
        if (nb == 0 || pinned_bytes_ + nb > max_bytes) return nullptr;
        if (infos_.size() >= infos_.capacity()) return nullptr;

        void * buf = nullptr;
        bool owned_externally = false;
        if (ext_alloc) {
            buf = ext_alloc(ext_ctx, nb, 64, ext_hint_bytes);
            if (buf) owned_externally = true;
        }
        if (!buf) {
            const int64_t avail = read_linux_mem_avail_mib();
            const int64_t nb_mib = static_cast<int64_t>((nb + 1048575u) / 1048576u);
            if (avail >= 0 && (avail - nb_mib) < min_avail_mib) return nullptr;
            if (qc::qc_aligned_alloc(&buf, 64, nb) != 0 || !buf) return nullptr;
        }
        TensorInfo copy = meta;
        copy.data = static_cast<const uint8_t *>(buf);
        infos_.push_back(std::move(copy));
        if (!owned_externally) bufs_.push_back(buf);
        out_ptr = &infos_.back();
        pinned_bytes_ += nb;
        return static_cast<uint8_t *>(buf);
    }

    size_t pinned_bytes() const { return pinned_bytes_; }
    int pinned_mib() const { return static_cast<int>(pinned_bytes_ / (1024u * 1024u)); }
    int pinned_count() const { return static_cast<int>(bufs_.size()); }

private:
    std::vector<TensorInfo> infos_;
    std::vector<void *> bufs_;
    size_t pinned_bytes_ = 0;
};

} // namespace qc
