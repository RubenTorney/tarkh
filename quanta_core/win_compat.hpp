// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once

// ============================================================================
// Tarkh Cross-Platform OS Compatibility Layer (Linux / Android / Apple / Win32)
// Zero external dependencies. On POSIX platforms this header compiles to thin
// inline pass-through wrappers with zero runtime overhead.
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(_WIN32)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <psapi.h>
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#include <malloc.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/utime.h>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <cpuid.h>
#endif
#if defined(__MINGW32__) || defined(__MINGW64__)
#include <dirent.h>
#include <unistd.h>
#endif

#include <mutex>
#include <unordered_map>

// Guard against noisy Win32 macros colliding with C++ identifiers
#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif
#ifdef ERROR
#undef ERROR
#endif
#ifdef IN
#undef IN
#endif
#ifdef OUT
#undef OUT
#endif
#ifdef OPTIONAL
#undef OPTIONAL
#endif
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#ifdef interface
#undef interface
#endif
#ifdef IGNORE
#undef IGNORE
#endif
#ifdef DELETE
#undef DELETE
#endif
#ifdef TRANSPARENT
#undef TRANSPARENT
#endif

#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#ifndef O_NOATIME
#define O_NOATIME 0
#endif
#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#ifndef SHUT_RDWR
#define SHUT_RDWR SD_BOTH
#endif
#ifndef SHUT_WR
#define SHUT_WR SD_SEND
#endif
#ifndef SHUT_RD
#define SHUT_RD SD_RECEIVE
#endif

#ifndef PROT_NONE
#define PROT_NONE  0x0
#endif
#ifndef PROT_READ
#define PROT_READ  0x1
#endif
#ifndef PROT_WRITE
#define PROT_WRITE 0x2
#endif

#ifndef MAP_SHARED
#define MAP_SHARED    0x01
#endif
#ifndef MAP_PRIVATE
#define MAP_PRIVATE   0x02
#endif
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS 0x20
#endif
#ifndef MAP_ANON
#define MAP_ANON MAP_ANONYMOUS
#endif
#ifndef MAP_FAILED
#define MAP_FAILED (reinterpret_cast<void *>(-1))
#endif

#ifndef MADV_NORMAL
#define MADV_NORMAL     0
#endif
#ifndef MADV_RANDOM
#define MADV_RANDOM     1
#endif
#ifndef MADV_SEQUENTIAL
#define MADV_SEQUENTIAL 2
#endif
#ifndef MADV_WILLNEED
#define MADV_WILLNEED   3
#endif
#ifndef MADV_DONTNEED
#define MADV_DONTNEED   4
#endif
#ifndef MS_ASYNC
#define MS_ASYNC 1
#endif
#ifndef MS_SYNC
#define MS_SYNC  4
#endif

#ifndef POSIX_FADV_NORMAL
#define POSIX_FADV_NORMAL     0
#endif
#ifndef POSIX_FADV_RANDOM
#define POSIX_FADV_RANDOM     1
#endif
#ifndef POSIX_FADV_SEQUENTIAL
#define POSIX_FADV_SEQUENTIAL 2
#endif
#ifndef POSIX_FADV_WILLNEED
#define POSIX_FADV_WILLNEED   3
#endif
#ifndef POSIX_FADV_DONTNEED
#define POSIX_FADV_DONTNEED   4
#endif

#ifndef _SC_PAGESIZE
#define _SC_PAGESIZE   30
#endif
#ifndef _SC_PHYS_PAGES
#define _SC_PHYS_PAGES 85
#endif

#ifndef RTLD_LAZY
#define RTLD_LAZY  0x0001
#endif
#ifndef RTLD_NOW
#define RTLD_NOW   0x0002
#endif
#ifndef RTLD_LOCAL
#define RTLD_LOCAL 0x0000
#endif

#ifndef RUSAGE_SELF
#define RUSAGE_SELF 0
#endif

#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif

struct rusage {
    struct { long tv_sec; long tv_usec; } ru_utime;
    struct { long tv_sec; long tv_usec; } ru_stime;
    long ru_maxrss;
    long ru_minflt;
    long ru_majflt;
};

// Ensure all open()/fopen() calls without explicit text flag default to _O_BINARY on Windows!
namespace qc {
struct WinBinaryModeInit {
    WinBinaryModeInit() noexcept {
        _set_fmode(_O_BINARY);
        SetConsoleOutputCP(CP_UTF8);
        SetConsoleCP(CP_UTF8);
        HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
        if (hOut && hOut != INVALID_HANDLE_VALUE) {
            DWORD mode = 0;
            if (GetConsoleMode(hOut, &mode)) {
                SetConsoleMode(hOut, mode | 0x0004u /* ENABLE_VIRTUAL_TERMINAL_PROCESSING */);
            }
        }
    }
};
inline WinBinaryModeInit g_win_binary_mode_init;

struct WinMmapEntry {
    HANDLE mapping = nullptr;
    bool   is_anon = false;
};

inline std::mutex & win_mmap_mutex() {
    static std::mutex m;
    return m;
}

inline std::unordered_map<void *, WinMmapEntry> & win_mmap_table() {
    static std::unordered_map<void *, WinMmapEntry> t;
    return t;
}

inline void win_ensure_wsa() noexcept {
    static std::once_flag once;
    std::call_once(once, []() {
        WSADATA wsa {};
        (void)WSAStartup(MAKEWORD(2, 2), &wsa);
    });
}

inline bool win_read_mem_bytes(uint64_t & total_bytes, uint64_t & avail_bytes) noexcept {
    MEMORYSTATUSEX st {};
    st.dwLength = sizeof(st);
    if (!GlobalMemoryStatusEx(&st)) return false;
    total_bytes = static_cast<uint64_t>(st.ullTotalPhys);
    avail_bytes = static_cast<uint64_t>(st.ullAvailPhys);
    return total_bytes > 0;
}

inline double win_read_process_rss_mib() noexcept {
    PROCESS_MEMORY_COUNTERS pmc {};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
    }
    return 0.0;
}

inline std::string win_cpu_brand() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    unsigned int regs[4] = {0, 0, 0, 0};
    unsigned int max_ext = 0;
    if (__get_cpuid(0x80000000u, &max_ext, &regs[1], &regs[2], &regs[3]) && max_ext >= 0x80000004u) {
        char brand[49] {};
        for (unsigned int i = 0; i < 3; ++i) {
            __get_cpuid(0x80000002u + i, &regs[0], &regs[1], &regs[2], &regs[3]);
            std::memcpy(brand + i * 16, regs, 16);
        }
        brand[48] = '\0';
        std::string s(brand);
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
        if (!s.empty()) return s;
    }
#endif
    return "Windows x86_64 CPU";
}
} // namespace qc

// 2-argument POSIX mkdir overload (MinGW <direct.h> only declares 1-arg mkdir)
inline int mkdir(const char * path, unsigned int /*mode*/) {
    return ::_mkdir(path);
}

// 64-bit file size helper (handles >4 GiB .tarkh/.gguf models safely on Windows!)
namespace qc {
inline int64_t qc_fd_size(int fd) noexcept {
    if (fd < 0) return -1;
    HANDLE h = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER sz {};
    if (!GetFileSizeEx(h, &sz)) return -1;
    return static_cast<int64_t>(sz.QuadPart);
}

inline int64_t qc_path_size(const char * path) noexcept {
    if (!path) return -1;
    struct __stat64 st {};
    if (::_stat64(path, &st) != 0) return -1;
    return static_cast<int64_t>(st.st_size);
}
} // namespace qc

// Thread-safe 64-bit positional pread / pwrite using Win32 OVERLAPPED (never moves file pointer!)
inline ssize_t pread(int fd, void * buf, size_t count, int64_t offset) {
    if (fd < 0 || (!buf && count > 0) || offset < 0) return -1;
    if (count == 0) return 0;
    HANDLE h = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) return -1;
    uint8_t * dst = static_cast<uint8_t *>(buf);
    size_t total = 0;
    uint64_t off = static_cast<uint64_t>(offset);
    while (total < count) {
        const size_t rem = count - total;
        const DWORD chunk = rem > 0x40000000u ? 0x40000000u : static_cast<DWORD>(rem);
        OVERLAPPED ov {};
        ov.Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        DWORD got = 0;
        if (!ReadFile(h, dst + total, chunk, &got, &ov)) {
            const DWORD err = GetLastError();
            if (err == ERROR_HANDLE_EOF) break;
            return total > 0 ? static_cast<ssize_t>(total) : -1;
        }
        if (got == 0) break;
        total += got;
        off += got;
        if (got < chunk) break;
    }
    return static_cast<ssize_t>(total);
}

inline ssize_t pwrite(int fd, const void * buf, size_t count, int64_t offset) {
    if (fd < 0 || (!buf && count > 0) || offset < 0) return -1;
    if (count == 0) return 0;
    HANDLE h = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) return -1;
    const uint8_t * src = static_cast<const uint8_t *>(buf);
    size_t total = 0;
    uint64_t off = static_cast<uint64_t>(offset);
    while (total < count) {
        const size_t rem = count - total;
        const DWORD chunk = rem > 0x40000000u ? 0x40000000u : static_cast<DWORD>(rem);
        OVERLAPPED ov {};
        ov.Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        DWORD wrote = 0;
        if (!WriteFile(h, src + total, chunk, &wrote, &ov)) {
            return total > 0 ? static_cast<ssize_t>(total) : -1;
        }
        if (wrote == 0) break;
        total += wrote;
        off += wrote;
    }
    return static_cast<ssize_t>(total);
}

inline int ftruncate(int fd, int64_t length) {
    return ::_chsize_s(fd, length) == 0 ? 0 : -1;
}

inline int fsync(int fd) {
    return ::_commit(fd);
}

inline void * mmap(void * /*addr*/, size_t length, int prot, int flags, int fd, int64_t offset) {
    if (length == 0) return MAP_FAILED;
    if ((flags & MAP_ANONYMOUS) || fd < 0) {
        DWORD fl = (prot & PROT_WRITE) ? PAGE_READWRITE : PAGE_READONLY;
        void * p = VirtualAlloc(nullptr, length, MEM_COMMIT | MEM_RESERVE, fl);
        if (!p) return MAP_FAILED;
        std::lock_guard<std::mutex> lk(qc::win_mmap_mutex());
        qc::win_mmap_table()[p] = qc::WinMmapEntry{ nullptr, true };
        return p;
    }
    HANDLE hFile = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    if (hFile == INVALID_HANDLE_VALUE) return MAP_FAILED;
    DWORD flProtect = PAGE_READONLY;
    DWORD dwAccess  = FILE_MAP_READ;
    if (prot & PROT_WRITE) {
        if (flags & MAP_SHARED) {
            flProtect = PAGE_READWRITE;
            dwAccess  = FILE_MAP_ALL_ACCESS;
        } else {
            flProtect = PAGE_WRITECOPY;
            dwAccess  = FILE_MAP_COPY;
        }
    }
    HANDLE hMap = CreateFileMappingW(hFile, nullptr, flProtect, 0, 0, nullptr);
    if (!hMap) return MAP_FAILED;
    const uint64_t uoff = static_cast<uint64_t>(offset);
    void * view = MapViewOfFile(
        hMap,
        dwAccess,
        static_cast<DWORD>(uoff >> 32),
        static_cast<DWORD>(uoff & 0xFFFFFFFFULL),
        length);
    if (!view) {
        CloseHandle(hMap);
        return MAP_FAILED;
    }
    {
        std::lock_guard<std::mutex> lk(qc::win_mmap_mutex());
        qc::win_mmap_table()[view] = qc::WinMmapEntry{ hMap, false };
    }
    return view;
}

inline int munmap(void * addr, size_t /*length*/) {
    if (!addr || addr == MAP_FAILED) return 0;
    qc::WinMmapEntry entry {};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(qc::win_mmap_mutex());
        auto & tbl = qc::win_mmap_table();
        auto it = tbl.find(addr);
        if (it != tbl.end()) {
            entry = it->second;
            tbl.erase(it);
            found = true;
        }
    }
    if (!found) {
        // Fallback if called on an untracked view
        UnmapViewOfFile(addr);
        return 0;
    }
    if (entry.is_anon) {
        VirtualFree(addr, 0, MEM_RELEASE);
    } else {
        UnmapViewOfFile(addr);
        if (entry.mapping) CloseHandle(entry.mapping);
    }
    return 0;
}

inline int madvise(void * addr, size_t length, int advice) {
    if (!addr || length == 0) return 0;
    if (advice == MADV_WILLNEED) {
        struct QcWinMemRangeEntry { void * VirtualAddress; SIZE_T NumberOfBytes; };
        using PrefetchFn = BOOL (WINAPI *)(HANDLE, ULONG_PTR, QcWinMemRangeEntry *, ULONG);
        static PrefetchFn pfn = reinterpret_cast<PrefetchFn>(
            GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory"));
        if (pfn) {
            QcWinMemRangeEntry range { addr, length };
            (void)pfn(GetCurrentProcess(), 1, &range, 0);
        }
    }
    return 0;
}

inline int posix_fadvise(int /*fd*/, int64_t /*offset*/, int64_t /*len*/, int /*advice*/) noexcept {
    return 0;
}

inline int mlock(const void * addr, size_t len) noexcept {
    if (!addr || len == 0) return 0;
    return VirtualLock(const_cast<void *>(addr), len) ? 0 : -1;
}

inline int munlock(const void * addr, size_t len) noexcept {
    if (!addr || len == 0) return 0;
    return VirtualUnlock(const_cast<void *>(addr), len) ? 0 : -1;
}

inline int msync(void * addr, size_t length, int flags) noexcept {
    if (!addr || length == 0) return 0;
    if (flags & MS_SYNC) {
        return FlushViewOfFile(addr, length) ? 0 : -1;
    }
    return 0;
}

inline int utimes(const char * path, const void * /*times*/) noexcept {
    if (!path) return -1;
    return ::_utime(path, nullptr);
}

inline long sysconf(int name) {
    if (name == _SC_PAGESIZE) {
        SYSTEM_INFO si {};
        GetSystemInfo(&si);
        return si.dwPageSize ? static_cast<long>(si.dwPageSize) : 4096L;
    }
    if (name == _SC_PHYS_PAGES) {
        uint64_t tot = 0, avail = 0;
        if (qc::win_read_mem_bytes(tot, avail)) {
            return static_cast<long>(tot / 4096ULL);
        }
    }
    return -1L;
}

inline int getrusage(int /*who*/, rusage * ru) {
    if (!ru) return -1;
    std::memset(ru, 0, sizeof(*ru));
    PROCESS_MEMORY_COUNTERS pmc {};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        ru->ru_maxrss = static_cast<long>(pmc.PeakWorkingSetSize / 1024ULL);
        ru->ru_majflt = static_cast<long>(pmc.PageFaultCount);
    }
    return 0;
}

inline void * dlopen(const char * filename, int /*flags*/) {
    if (!filename) return static_cast<void *>(GetModuleHandleA(nullptr));
    if (std::strcmp(filename, "libvulkan.so") == 0 || std::strcmp(filename, "libvulkan.so.1") == 0) {
        return static_cast<void *>(LoadLibraryA("vulkan-1.dll"));
    }
    if (std::strcmp(filename, "libOpenCL.so") == 0 || std::strcmp(filename, "libOpenCL.so.1") == 0) {
        return static_cast<void *>(LoadLibraryA("OpenCL.dll"));
    }
    return static_cast<void *>(LoadLibraryA(filename));
}

inline void * dlsym(void * handle, const char * symbol) {
    if (!handle || !symbol) return nullptr;
    return reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(handle), symbol));
}

inline int dlclose(void * handle) {
    if (!handle) return 0;
    return FreeLibrary(static_cast<HMODULE>(handle)) ? 0 : -1;
}

namespace qc {

inline int qc_aligned_alloc(void ** ptr, size_t alignment, size_t size) noexcept {
    if (!ptr) return -1;
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    void * p = _aligned_malloc(size ? size : 1, alignment);
    if (!p) { *ptr = nullptr; return -1; }
    *ptr = p;
    return 0;
}

inline void qc_aligned_free(void * ptr) noexcept {
    if (ptr) _aligned_free(ptr);
}

using qc_socket_t = intptr_t;
constexpr qc_socket_t QC_INVALID_SOCKET = -1;

inline void qc_close_socket(qc_socket_t s) noexcept {
    if (s >= 0) ::closesocket(static_cast<SOCKET>(s));
}

inline void qc_shutdown_socket(qc_socket_t s) noexcept {
    if (s >= 0) ::shutdown(static_cast<SOCKET>(s), SD_BOTH);
}

inline int qc_setsockopt_int(qc_socket_t s, int level, int optname, int val) noexcept {
    return ::setsockopt(static_cast<SOCKET>(s), level, optname,
                        reinterpret_cast<const char *>(&val), sizeof(val));
}

inline int qc_poll(WSAPOLLFD * fds, unsigned long nfds, int timeout_ms) noexcept {
    return ::WSAPoll(fds, nfds, timeout_ms);
}

inline ssize_t qc_recv_peek_nb(qc_socket_t s, char * buf, size_t len) noexcept {
    // Only call after WSAPoll reported POLLIN/POLLHUP; preserve WSAGetLastError across ioctlsocket!
    u_long nb = 1;
    ioctlsocket(static_cast<SOCKET>(s), FIONBIO, &nb);
    const int n = ::recv(static_cast<SOCKET>(s), buf, static_cast<int>(len), MSG_PEEK);
    const int saved_err = (n < 0) ? WSAGetLastError() : 0;
    nb = 0;
    ioctlsocket(static_cast<SOCKET>(s), FIONBIO, &nb);
    if (n < 0) WSASetLastError(saved_err);
    return static_cast<ssize_t>(n);
}

inline bool qc_sock_would_block() noexcept {
    const int e = WSAGetLastError();
    return e == WSAEWOULDBLOCK || e == WSAEINTR;
}

// Opens a temporary spill file that auto-deletes on close/crash (exact POSIX open+unlink semantics!)
inline int qc_open_unlinked_temp(const std::string & path) noexcept {
    HANDLE h = CreateFileA(
        path.c_str(),
        GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) return -1;
    const int fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(h), _O_RDWR | _O_BINARY);
    if (fd < 0) CloseHandle(h);
    return fd;
}

inline std::string qc_temp_dir() {
    char buf[MAX_PATH + 1] {};
    const DWORD n = GetTempPathA(MAX_PATH, buf);
    if (n > 0 && n <= MAX_PATH) {
        std::string s(buf, n);
        while (!s.empty() && (s.back() == '\\' || s.back() == '/')) s.pop_back();
        if (!s.empty()) return s;
    }
    return ".";
}

inline int qc_rename_replace(const char * src, const char * dst) noexcept {
    if (!src || !dst) return -1;
    return MoveFileExA(src, dst, MOVEFILE_REPLACE_EXISTING) ? 0 : -1;
}

inline void qc_mkdir_p(const std::string & dir) noexcept {
    if (dir.empty()) return;
    std::string cur;
    cur.reserve(dir.size());
    for (size_t i = 0; i < dir.size(); ++i) {
        cur.push_back(dir[i]);
        if ((dir[i] == '/' || dir[i] == '\\') && cur.size() > 1) {
            if (!(cur.size() == 3 && cur[1] == ':')) {
                (void)::_mkdir(cur.c_str());
            }
        }
    }
    if (!(dir.size() == 2 && dir[1] == ':')) {
        (void)::_mkdir(dir.c_str());
    }
}

} // namespace qc

#else // POSIX (Linux / Android / macOS / iOS)

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

namespace qc {

inline void win_ensure_wsa() noexcept {}

inline int64_t qc_fd_size(int fd) noexcept {
    if (fd < 0) return -1;
    struct stat st {};
    if (::fstat(fd, &st) != 0) return -1;
    return static_cast<int64_t>(st.st_size);
}

inline int64_t qc_path_size(const char * path) noexcept {
    if (!path) return -1;
    struct stat st {};
    if (::stat(path, &st) != 0) return -1;
    return static_cast<int64_t>(st.st_size);
}

inline int qc_aligned_alloc(void ** ptr, size_t alignment, size_t size) noexcept {
    return ::posix_memalign(ptr, alignment, size);
}

inline void qc_aligned_free(void * ptr) noexcept {
    std::free(ptr);
}

using qc_socket_t = int;
constexpr qc_socket_t QC_INVALID_SOCKET = -1;

inline void qc_close_socket(qc_socket_t s) noexcept {
    if (s >= 0) ::close(s);
}

inline void qc_shutdown_socket(qc_socket_t s) noexcept {
    if (s >= 0) ::shutdown(s, SHUT_RDWR);
}

inline int qc_setsockopt_int(qc_socket_t s, int level, int optname, int val) noexcept {
    return ::setsockopt(s, level, optname, &val, sizeof(val));
}

inline int qc_poll(struct pollfd * fds, nfds_t nfds, int timeout_ms) noexcept {
    return ::poll(fds, nfds, timeout_ms);
}

inline ssize_t qc_recv_peek_nb(qc_socket_t s, char * buf, size_t len) noexcept {
    return ::recv(s, buf, len, MSG_PEEK | MSG_DONTWAIT);
}

inline bool qc_sock_would_block() noexcept {
    return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
}

inline int qc_open_unlinked_temp(const std::string & path) noexcept {
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd >= 0) ::unlink(path.c_str());
    return fd;
}

inline std::string qc_temp_dir() {
    if (const char * td = std::getenv("TMPDIR"); td && *td) return std::string(td);
    return "/tmp";
}

inline int qc_rename_replace(const char * src, const char * dst) noexcept {
    if (!src || !dst) return -1;
    return ::rename(src, dst);
}

inline void qc_mkdir_p(const std::string & dir) noexcept {
    if (dir.empty()) return;
    std::string cur;
    cur.reserve(dir.size());
    for (size_t i = 0; i < dir.size(); ++i) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' && cur.size() > 1) {
            (void)::mkdir(cur.c_str(), 0700);
        }
    }
    (void)::mkdir(dir.c_str(), 0700);
}

} // namespace qc

#endif // _WIN32

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
namespace qc {
// Zero-dependency x86_64 CPUID + XGETBV runtime feature check (avoids __cpu_model/__cpu_features2 link deps!)
inline void x86_detect_vnni_caps(bool & has_avx512vnni, bool & has_avxvnni) noexcept {
    has_avx512vnni = false;
    has_avxvnni = false;
#if defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7u) return;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return;
    const bool osxsave = (ecx & (1u << 27)) != 0;
    const bool avx     = (ecx & (1u << 28)) != 0;
    if (!osxsave || !avx) return;
    uint32_t xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
    const bool os_avx    = (xcr0_lo & 0x06u) == 0x06u;
    const bool os_avx512 = (xcr0_lo & 0xE6u) == 0xE6u;
    if (!os_avx) return;

    unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
    __cpuid_count(7, 0, eax7, ebx7, ecx7, edx7);
    const bool has_avx2     = (ebx7 & (1u << 5)) != 0;
    const bool has_avx512f  = (ebx7 & (1u << 16)) != 0;
    const bool has_avx512bw = (ebx7 & (1u << 30)) != 0;
    const bool has_avx512vl = (ebx7 & (1u << 31)) != 0;
    const bool has_512vnni  = (ecx7 & (1u << 11)) != 0;
    if (os_avx512 && has_avx512f && has_avx512bw && has_avx512vl && has_512vnni) {
        has_avx512vnni = true;
    }
    if (has_avx2 && eax7 >= 1u) {
        unsigned int eax71 = 0, ebx71 = 0, ecx71 = 0, edx71 = 0;
        __cpuid_count(7, 1, eax71, ebx71, ecx71, edx71);
        if ((eax71 & (1u << 4)) != 0) {
            has_avxvnni = true;
        }
    }
#endif
}
} // namespace qc
#endif
