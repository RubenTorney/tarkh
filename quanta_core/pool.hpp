#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <mutex>
#if defined(__APPLE__)
#include <pthread.h>
#include <sys/sysctl.h>
#else
#include <sched.h>
#endif
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace qc {

inline std::vector<int> detect_fast_cpus(int requested = 0) {
#if defined(__APPLE__)
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) != 0 || pcores <= 0) {
        pcores = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    }
    int n = (requested > 0) ? requested : pcores;
    n = std::max(1, std::min(n, std::max(1, static_cast<int>(std::thread::hardware_concurrency()))));
    std::vector<int> out;
    out.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) out.push_back(i);
    return out;
#else
    struct CpuFreq { int cpu; long freq; };
    std::vector<CpuFreq> cpus;
    for (int i = 0; i < 64; ++i) {
        std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/cpuinfo_max_freq";
        std::ifstream f(p);
        long freq = 0;
        if (f >> freq && freq > 0) cpus.push_back({i, freq});
    }
    if (cpus.empty()) {
        int n = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        if (requested > 0) n = std::min(n, requested);
        std::vector<int> out;
        for (int i = 0; i < n; ++i) out.push_back(i);
        return out;
    }
    std::sort(cpus.begin(), cpus.end(), [](const CpuFreq & a, const CpuFreq & b) {
        return a.freq != b.freq ? a.freq > b.freq : a.cpu < b.cpu;
    });
    long max_f = cpus.front().freq;
    long min_f = cpus.back().freq;
    std::vector<int> fast;
    if (min_f * 5 < max_f * 4) {
        for (auto & c : cpus) if (c.freq > min_f) fast.push_back(c.cpu);
    }
    if (fast.size() < 2) {
        fast.clear();
        for (auto & c : cpus) fast.push_back(c.cpu);
    }
    if (requested > 0 && requested < static_cast<int>(fast.size())) {
        fast.resize(static_cast<size_t>(requested));
    } else if (requested > static_cast<int>(fast.size())) {
        // User explicitly asked for more cores than fast cluster.
        fast.clear();
        for (size_t i = 0; i < cpus.size() && static_cast<int>(i) < requested; ++i) {
            fast.push_back(cpus[i].cpu);
        }
    }
    return fast;
#endif
}

inline void pin_current_thread(int cpu) {
    if (cpu < 0) return;
#if defined(__APPLE__)
    (void)cpu;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
#endif
}

inline void cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Ultra-low-latency spin-wait threadpool with dynamic lock-free work stealing.
// Workers spin during an active token (begin_active..end_active) for <0.3us barriers,
// and sleep cleanly on a condvar between tokens (0% idle CPU).
class ThreadPool {
public:
    using TaskFn = void (*)(void * ctx, int tid, int n_threads);

    explicit ThreadPool(int n_threads = 0) {
        cpus_ = detect_fast_cpus(n_threads);
        n_threads_ = static_cast<int>(cpus_.size());
        pin_current_thread(cpus_[0]); // main thread gets fastest core (Cortex-X4!)
        workers_.reserve(static_cast<size_t>(n_threads_ - 1));
        for (int t = 1; t < n_threads_; ++t) {
            workers_.emplace_back(&ThreadPool::worker_loop, this, t, cpus_[t]);
        }
    }

    ~ThreadPool() {
        stop_.store(true, std::memory_order_release);
        active_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        gen_.fetch_add(1, std::memory_order_acq_rel);
        for (auto & w : workers_) if (w.joinable()) w.join();
    }

    int n_threads() const { return n_threads_; }
    const std::vector<int> & cpus() const { return cpus_; }

    void begin_active() {
        pin_current_thread(cpus_[0]);
        if (!active_.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(mu_);
            active_.store(true, std::memory_order_release);
            cv_.notify_all();
        }
    }

    void end_active() {
        active_.store(false, std::memory_order_release);
    }

    // Run fn(ctx, tid, n_threads) across all threads with a single spin-barrier.
    void run(TaskFn fn, void * ctx) {
        if (n_threads_ == 1) {
            fn(ctx, 0, 1);
            return;
        }
        cur_fn_ = fn;
        cur_ctx_ = ctx;
        done_count_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);

        fn(ctx, 0, n_threads_);

        const int expected = n_threads_ - 1;
        while (done_count_.load(std::memory_order_acquire) < expected) {
            cpu_relax();
        }
    }

    // Hybrid static-first (75% zero-atomic contiguous slices) + tail work-stealing (25%).
    // Preserves end - start <= grain on every callback invocation.
    template <typename Fn>
    void parallel_steal(int total, int grain, Fn && fn) {
        if (total <= 0) return;
        if (n_threads_ == 1 || total <= grain) {
            fn(0, total);
            return;
        }
        using FnDecay = std::remove_reference_t<Fn>;
        const int n_chunks = (total + grain - 1) / grain;
        if (n_chunks <= n_threads_) {
            struct StaticCtx {
                int total;
                int grain;
                FnDecay * fn;
            };
            StaticCtx sctx{total, grain, &fn};
            run([](void * p, int tid, int /*nth*/) {
                auto * c = static_cast<StaticCtx *>(p);
                int start = tid * c->grain;
                if (start < c->total) {
                    (*c->fn)(start, std::min(start + c->grain, c->total));
                }
            }, &sctx);
            return;
        }
        const int static_per_t = (n_chunks * 3) / (4 * n_threads_);
        const int static_total = static_per_t * n_threads_ * grain;
        struct StealCtx {
            std::atomic<int> next;
            int total;
            int grain;
            int static_per_t;
            FnDecay * fn;
        };
        StealCtx sctx{static_total, total, grain, static_per_t, &fn};
        run([](void * p, int tid, int /*nth*/) {
            auto * c = static_cast<StealCtx *>(p);
            const int g = c->grain;
            const int tot = c->total;
            const int s0 = tid * c->static_per_t * g;
            const int s1 = std::min(s0 + c->static_per_t * g, tot);
            for (int pos = s0; pos < s1; pos += g) {
                (*c->fn)(pos, std::min(pos + g, tot));
            }
            while (true) {
                int start = c->next.fetch_add(g, std::memory_order_relaxed);
                if (start >= tot) break;
                (*c->fn)(start, std::min(start + g, tot));
            }
        }, &sctx);
    }

private:
    std::vector<int> cpus_;
    int n_threads_ = 1;
    std::vector<std::thread> workers_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> active_{false};

    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) TaskFn cur_fn_ = nullptr;
    void * cur_ctx_ = nullptr;
    alignas(64) std::atomic<int> done_count_{0};

    void worker_loop(int tid, int cpu) {
        pin_current_thread(cpu);
        uint64_t seen = 0;
        // Post-active spin grace (~150-300 us) keeps workers hot across back-to-back
        // token decode / EAGLE-3 draft / verify calls (zero futex wake jitter!),
        // then sleeps cleanly on condvar (0% idle CPU between requests).
        constexpr int kIdleSpinGrace = 4000;
        int idle_spins = 0;
        while (!stop_.load(std::memory_order_acquire)) {
            uint64_t cur = gen_.load(std::memory_order_acquire);
            if (cur != seen) {
                seen = cur;
                idle_spins = 0;
                if (stop_.load(std::memory_order_acquire)) break;
                cur_fn_(cur_ctx_, tid, n_threads_);
                done_count_.fetch_add(1, std::memory_order_release);
                continue;
            }
            if (active_.load(std::memory_order_acquire)) {
                idle_spins = 0;
                cpu_relax();
                continue;
            }
            if (idle_spins < kIdleSpinGrace) {
                ++idle_spins;
                cpu_relax();
                continue;
            }
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] {
                    return stop_.load(std::memory_order_relaxed) ||
                           active_.load(std::memory_order_relaxed) ||
                           gen_.load(std::memory_order_relaxed) != seen;
                });
                if (stop_.load(std::memory_order_acquire)) break;
                idle_spins = 0;
                // Re-pin on wakeup (Android OneUI can reset cpuset while idle!)
                pin_current_thread(cpu);
            }
        }
    }
};

} // namespace qc
