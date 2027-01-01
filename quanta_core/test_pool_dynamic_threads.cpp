// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ruben Torney / Tarkh / quanta_core
//
// Regression stress test for Issue #67:
// Verifies ThreadPool::run(), parallel_steal(), and parallel_dynamic() are 100% free of
// stale-generation double-execution, stack-use-after-return (ASan), data races (TSan),
// and lost wakeups across rapid dynamic thread-count transitions (5 -> 3 -> 5 -> 2 -> 5 -> 1 -> 5)
// both with and without begin_active() / end_active().

#include "pool.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

static constexpr uint64_t kMagicAlive = 0x5441524B485F4F4BULL;
static constexpr uint64_t kMagicDead  = 0xDEADBEEFDEADBEEFULL;

struct StackCtx {
    volatile uint64_t magic;
    int expected_nth;
    std::atomic<uint32_t> tid_mask;
    std::atomic<int> call_count;
};

__attribute__((noinline))
static void run_one_stack_barrier(qc::ThreadPool & pool, int iter) {
    StackCtx ctx{kMagicAlive, pool.n_threads(), 0u, 0};
    pool.run([](void * p, int tid, int nth) {
        auto * c = static_cast<StackCtx *>(p);
        if (c->magic != kMagicAlive) {
            std::fprintf(stderr, "[FAIL] StackCtx UAR/corruption detected on tid=%d magic=0x%llx\n",
                         tid, static_cast<unsigned long long>(c->magic));
            std::abort();
        }
        if (nth != c->expected_nth || tid < 0 || tid >= nth) {
            std::fprintf(stderr, "[FAIL] invalid tid=%d nth=%d expected=%d\n",
                         tid, nth, c->expected_nth);
            std::abort();
        }
        const uint32_t bit = (tid < 32) ? (1u << tid) : 0u;
        const uint32_t prev = c->tid_mask.fetch_or(bit, std::memory_order_relaxed);
        if (bit != 0u && (prev & bit) != 0u) {
            std::fprintf(stderr, "[FAIL] duplicate execution on tid=%d\n", tid);
            std::abort();
        }
        c->call_count.fetch_add(1, std::memory_order_relaxed);
        if (tid == 1) {
            // Slight stagger on worker 1 to expose premature barrier exit / stack UAR.
            volatile int acc = 0;
            for (int k = 0; k < 256; ++k) acc += k;
            (void)acc;
        }
    }, &ctx);

    const int nth = ctx.expected_nth;
    const uint32_t want_mask = (nth < 32) ? ((1u << nth) - 1u) : ~0u;
    if (ctx.call_count.load(std::memory_order_relaxed) != nth ||
        ctx.tid_mask.load(std::memory_order_relaxed) != want_mask) {
        std::fprintf(stderr, "[FAIL] iter=%d mismatch calls=%d/%d mask=0x%x/0x%x\n",
                     iter, ctx.call_count.load(), nth, ctx.tid_mask.load(), want_mask);
        std::abort();
    }
    ctx.magic = kMagicDead;
}

} // namespace

int main() {
    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int max_t = std::min(5, hw);
    qc::ThreadPool pool(max_t);
    const int eff_max = pool.max_threads();
    std::printf("[test_pool_dynamic_threads] max_threads=%d\n", eff_max);

    const int seq[] = { eff_max, std::max(1, eff_max - 2), eff_max, std::max(1, eff_max - 3),
                        1, eff_max, std::max(1, eff_max - 1), std::max(1, eff_max - 2), eff_max };
    const int seq_len = static_cast<int>(sizeof(seq) / sizeof(seq[0]));

    // Phase 1: Rapid thread shrink/expand inside active bursts (mirrors Android cpuset / core_ctl recovery).
    pool.begin_active();
    for (int it = 0; it < 2000; ++it) {
        if ((it % 7) == 0) {
            const int target = seq[(it / 7) % seq_len];
            pool.set_active_threads(target);
        }
        run_one_stack_barrier(pool, it);

        // Verify parallel_steal and parallel_dynamic stack contexts too.
        constexpr int N = 257;
        std::vector<int> hits(N, 0);
        pool.parallel_steal(N, 8, [&](int s, int e) {
            for (int i = s; i < e; ++i) hits[static_cast<size_t>(i)] += 1;
        });
        for (int i = 0; i < N; ++i) {
            if (hits[static_cast<size_t>(i)] != 1) {
                std::fprintf(stderr, "[FAIL] parallel_steal iter=%d idx=%d hits=%d\n", it, i, hits[static_cast<size_t>(i)]);
                return 1;
            }
        }
        pool.parallel_dynamic(64, [&](int s, int e) {
            for (int i = s; i < e; ++i) hits[static_cast<size_t>(i)] += 2;
        });
        for (int i = 0; i < 64; ++i) {
            if (hits[static_cast<size_t>(i)] != 3) {
                std::fprintf(stderr, "[FAIL] parallel_dynamic iter=%d idx=%d hits=%d\n", it, i, hits[static_cast<size_t>(i)]);
                return 1;
            }
        }
    }
    pool.end_active();

    // Phase 2: Forced sleep-and-wake across shrink->idle->expand (verifies parked workers with stale `seen`
    // NEVER execute completed generations AND Dekker wakeup never loses a wakeup when !active_).
    for (int round = 0; round < 30; ++round) {
        const int low = std::max(1, eff_max - 2);
        pool.set_active_threads(low);
        pool.begin_active();
        for (int k = 0; k < 20; ++k) run_one_stack_barrier(pool, 10000 + round * 100 + k);
        pool.end_active();

        // Let workers settle into cv_.wait() (sleeping_mask_ bits set).
        std::this_thread::sleep_for(std::chrono::milliseconds(3));

        // Expand back to full threads WITHOUT begin_active() first (tests Dekker sleeping_mask_ wake!).
        pool.set_active_threads(eff_max);
        run_one_stack_barrier(pool, 20000 + round * 100);

        // And expand WITH begin_active() immediately active (mirrors Issue #67 mid-turn core_ctl recovery!).
        pool.set_active_threads(low);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        pool.begin_active();
        for (int k = 0; k < 10; ++k) run_one_stack_barrier(pool, 30000 + round * 100 + k);
        pool.set_active_threads(eff_max);
        for (int k = 0; k < 20; ++k) run_one_stack_barrier(pool, 40000 + round * 100 + k);
        pool.end_active();
    }

    std::printf("[PASS] test_pool_dynamic_threads: 0 UAR, 0 duplicates, 0 lost wakeups!\n");
    return 0;
}
