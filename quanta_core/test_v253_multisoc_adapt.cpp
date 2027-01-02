// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
// Tarkh v2.5.3 Universal Multi-SoC Auto-Adaptation & Anti-Regression Test Suite
#include "adreno_vk.hpp"
#include "http_server.hpp"
#include "pool.hpp"
#include "quanta_expert_pool.hpp"
#include "tarkh_telemetry.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

static int g_fails = 0;

#define CHECK(cond, msg, ...)                                                     \
    do {                                                                          \
        if (!(cond)) {                                                            \
            ++g_fails;                                                            \
            std::fprintf(stderr, "  [FAIL] " msg "\n", ##__VA_ARGS__);            \
        } else {                                                                  \
            std::printf("  [PASS] " msg "\n", ##__VA_ARGS__);                     \
        }                                                                         \
    } while (0)

static std::vector<qc::CpuProbeEntry> make_soc(
    std::initializer_list<std::tuple<int, long, uint32_t>> specs) {
    std::vector<qc::CpuProbeEntry> out;
    int cpu = 0;
    for (const auto & [cnt, freq_khz, part] : specs) {
        for (int i = 0; i < cnt; ++i) {
            out.push_back(qc::CpuProbeEntry{ cpu++, freq_khz, 0, -1, part, false });
        }
    }
    return out;
}

int main() {
    std::printf("=== [1/6] Universal ARM64 Multi-SoC Topology Classifier ===\n");
    {
        // 1. Samsung Galaxy S24 Ultra (Snapdragon 8 Gen 3: 2x A520 + 5x A720 + 1x X4)
        auto s24u = qc::classify_arm64_cpu_entries(
            make_soc({ {2, 2265600, 0xd80u}, {2, 2956800, 0xd81u}, {3, 3148800, 0xd81u}, {1, 3398400, 0xd82u} }),
            /*is_android=*/true);
        CHECK(s24u.topology_class == qc::CpuTopologyClass::BigLittle &&
              s24u.fast_cores == 6 && s24u.little_cores == 2 &&
              s24u.decode_threads == 6 && s24u.prefill_threads == 6,
              "S24 Ultra (SD8G3 1+5+2): class=%s fast=%d little=%d dec=%d pp=%d",
              qc::cpu_topology_class_name(s24u.topology_class), s24u.fast_cores, s24u.little_cores,
              s24u.decode_threads, s24u.prefill_threads);

        // 2. POCO X7 Pro (MediaTek Dimensity 8400-Ultra: 4x A725 2.10 + 3x A725 3.00 + 1x A725 3.25)
        auto d8400 = qc::classify_arm64_cpu_entries(
            make_soc({ {4, 2100000, 0xd87u}, {3, 3000000, 0xd87u}, {1, 3250000, 0xd87u} }),
            /*is_android=*/true);
        CHECK(d8400.topology_class == qc::CpuTopologyClass::AllBigCore &&
              d8400.fast_cores == 8 && d8400.little_cores == 0 &&
              d8400.decode_threads == 6 && d8400.prefill_threads == 7,
              "Dimensity 8400-Ultra (8x A725 All-Big-Core): class=%s fast=%d little=%d dec=%d pp=%d",
              qc::cpu_topology_class_name(d8400.topology_class), d8400.fast_cores, d8400.little_cores,
              d8400.decode_threads, d8400.prefill_threads);

        // 3. MediaTek Dimensity 9300 (4x A720 2.00 + 3x X4 2.85 + 1x X4 3.25)
        auto d9300 = qc::classify_arm64_cpu_entries(
            make_soc({ {4, 2000000, 0xd81u}, {3, 2850000, 0xd82u}, {1, 3250000, 0xd82u} }),
            /*is_android=*/true);
        CHECK(d9300.topology_class == qc::CpuTopologyClass::AllBigCore &&
              d9300.fast_cores == 8 && d9300.little_cores == 0 &&
              d9300.decode_threads == 6 && d9300.prefill_threads == 7,
              "Dimensity 9300 (4x X4 + 4x A720): class=%s fast=%d dec=%d pp=%d",
              qc::cpu_topology_class_name(d9300.topology_class), d9300.fast_cores,
              d9300.decode_threads, d9300.prefill_threads);

        // 4. MediaTek Dimensity 9400 (4x A720 2.40 + 3x X4 3.30 + 1x X925 3.62)
        auto d9400 = qc::classify_arm64_cpu_entries(
            make_soc({ {4, 2400000, 0xd81u}, {3, 3300000, 0xd82u}, {1, 3620000, 0xd85u} }),
            /*is_android=*/true);
        CHECK(d9400.topology_class == qc::CpuTopologyClass::AllBigCore &&
              d9400.fast_cores == 8 && d9400.little_cores == 0 &&
              d9400.decode_threads == 6 && d9400.prefill_threads == 7,
              "Dimensity 9400 (1x X925 + 3x X4 + 4x A720): class=%s fast=%d dec=%d pp=%d",
              qc::cpu_topology_class_name(d9400.topology_class), d9400.fast_cores,
              d9400.decode_threads, d9400.prefill_threads);

        // 5. Snapdragon 8 Elite (6x Oryon-M 3.53 + 2x Oryon-L 4.32, all part=0x002)
        auto sd8e = qc::classify_arm64_cpu_entries(
            make_soc({ {6, 3532800, 0x002u}, {2, 4320000, 0x002u} }),
            /*is_android=*/true);
        CHECK(sd8e.topology_class == qc::CpuTopologyClass::AllBigCore &&
              sd8e.fast_cores == 8 && sd8e.little_cores == 0 &&
              sd8e.decode_threads == 6 && sd8e.prefill_threads == 7,
              "Snapdragon 8 Elite (2x Oryon-L + 6x Oryon-M): class=%s fast=%d dec=%d pp=%d",
              qc::cpu_topology_class_name(sd8e.topology_class), sd8e.fast_cores,
              sd8e.decode_threads, sd8e.prefill_threads);

        // 6. Samsung Exynos 2400 (4x A520 + 3x A720 + 2x A720 + 1x X4)
        auto ex2400 = qc::classify_arm64_cpu_entries(
            make_soc({ {4, 1950000, 0xd80u}, {3, 2600000, 0xd81u}, {2, 2900000, 0xd81u}, {1, 3210000, 0xd82u} }),
            /*is_android=*/true);
        CHECK(ex2400.topology_class == qc::CpuTopologyClass::BigLittle &&
              ex2400.fast_cores == 6 && ex2400.little_cores == 4 &&
              ex2400.decode_threads == 6 && ex2400.prefill_threads == 6,
              "Exynos 2400 (10-core 1+2+3+4): class=%s fast=%d little=%d dec=%d pp=%d",
              qc::cpu_topology_class_name(ex2400.topology_class), ex2400.fast_cores, ex2400.little_cores,
              ex2400.decode_threads, ex2400.prefill_threads);

        // 7. Google Pixel Tensor G4 (4x A520 + 3x A720 + 1x X4) & Tensor G5 (2x A520 + 5x A725 + 1x X4)
        auto tg4 = qc::classify_arm64_cpu_entries(
            make_soc({ {4, 1920000, 0xd80u}, {3, 2600000, 0xd81u}, {1, 3100000, 0xd82u} }),
            /*is_android=*/true);
        auto tg5 = qc::classify_arm64_cpu_entries(
            make_soc({ {2, 2250000, 0xd80u}, {5, 3050000, 0xd87u}, {1, 3780000, 0xd82u} }),
            /*is_android=*/true);
        CHECK(tg4.fast_cores == 4 && tg4.little_cores == 4 && tg4.decode_threads == 4 &&
              tg5.fast_cores == 6 && tg5.little_cores == 2 && tg5.decode_threads == 6,
              "Pixel Tensor G4 (4P+4L) & G5 (6P+2L): tg4=%dP/%dL tg5=%dP/%dL",
              tg4.fast_cores, tg4.little_cores, tg5.fast_cores, tg5.little_cores);

        // 8. Dimensity 7300 (4x A55 2.00 + 4x A78 2.50) & Raspberry Pi 5 (4x A76 2.40)
        auto d7300 = qc::classify_arm64_cpu_entries(
            make_soc({ {4, 2000000, 0xd05u}, {4, 2500000, 0xd41u} }),
            /*is_android=*/true);
        auto pi5 = qc::classify_arm64_cpu_entries(
            make_soc({ {4, 2400000, 0xd0bu} }),
            /*is_android=*/false);
        CHECK(d7300.fast_cores == 4 && d7300.little_cores == 4 &&
              pi5.topology_class == qc::CpuTopologyClass::Symmetric &&
              pi5.fast_cores == 4 && pi5.decode_threads == 4 && pi5.prefill_threads == 4,
              "Dimensity 7300 (4P+4L) & Raspberry Pi 5 (4x A76 Symmetric)");

        // 9. P1 #7 regression guard: 1 core temporarily missing CPU part / offline on All-Big-Core
        auto d8400_parked = qc::classify_arm64_cpu_entries(
            make_soc({ {4, 2100000, 0xd87u}, {3, 3000000, 0xd87u}, {1, 3250000, 0u} }),
            /*is_android=*/true);
        CHECK(d8400_parked.topology_class == qc::CpuTopologyClass::AllBigCore &&
              d8400_parked.fast_cores == 8 && d8400_parked.decode_threads == 6 &&
              d8400_parked.prefill_threads == 7,
              "Dimensity 8400 with 1 parked/unreported core stays All-Big-Core (fast=%d dec=%d pp=%d)",
              d8400_parked.fast_cores, d8400_parked.decode_threads, d8400_parked.prefill_threads);
    }

    std::printf("\n=== [2/6] ThreadPool Adaptive Prefill/Decode Switching ===\n");
    {
        qc::ThreadPool pool(4);
        const int cap = pool.max_threads();
        const int dec_t = std::max(1, cap - 1);
        const int pp_t  = cap;
        pool.set_adaptive_batch_threads(dec_t, pp_t);
        CHECK(pool.n_threads() == dec_t && pool.batch_decode_threads() == dec_t &&
              pool.batch_prefill_threads() == pp_t,
              "set_adaptive_batch_threads(dec=%d, pp=%d) active=%d", dec_t, pp_t, pool.n_threads());
        pool.begin_active();
        bool math_ok = true;
        for (int it = 0; it < 40; ++it) {
            const int B = (it % 2 == 0) ? 64 : 1;
            pool.adapt_for_batch(B);
            const int exp_t = (B >= 16) ? pp_t : dec_t;
            if (pool.n_threads() != exp_t) math_ok = false;
            std::atomic<int64_t> sum{0};
            pool.parallel_steal(1024, 32, [&](int r0, int r1) {
                int64_t s = 0;
                for (int i = r0; i < r1; ++i) s += i;
                sum.fetch_add(s, std::memory_order_relaxed);
            });
            if (sum.load() != (1023LL * 1024LL) / 2LL) math_ok = false;
        }
        // P0 #1 regression guard: PowerGovernor / `/power eco` set_active_threads(cap_low) MUST NOT
        // be clobbered by subsequent adapt_for_batch(64) / adapt_for_batch(1) calls!
        const int eco_cap = std::max(1, dec_t - 1);
        pool.set_active_threads(eco_cap);
        pool.adapt_for_batch(64);
        const int after_pp_eco = pool.n_threads();
        pool.adapt_for_batch(1);
        const int after_dec_eco = pool.n_threads();
        pool.set_active_threads(cap);
        pool.adapt_for_batch(64);
        const int after_restore_pp = pool.n_threads();
        pool.adapt_for_batch(1);
        const int after_restore_dec = pool.n_threads();
        pool.end_active();
        CHECK(math_ok, "40 rapid prefill<->decode thread switches bit-exact");
        CHECK(after_pp_eco == eco_cap && after_dec_eco == eco_cap &&
              after_restore_pp == pp_t && after_restore_dec == dec_t,
              "set_active_threads(%d) cap respected across adapt_for_batch (pp=%d dec=%d) & restored (%d/%d)",
              eco_cap, after_pp_eco, after_dec_eco, after_restore_pp, after_restore_dec);
    }

    std::printf("\n=== [3/6] OEM-Aware Android QuantaExpertPool Activation ===\n");
    {
        constexpr uint64_t MiB = 1048576ULL;
        // POCO X7 Pro (HyperOS 12 GB, MemAvail=6092 MiB, MiniCPM-o v2-M 9268 MiB, core=1014 MiB, ctx=15360 kv=45 MiB)
        const bool poco_m_15k = qc::should_activate_android_quanta_pool(
            11264ULL * MiB, 6092ULL * MiB, 9268ULL * MiB, 1014ULL * MiB, 45ULL * MiB, "hyperos_miui");
        // POCO X7 Pro with smaller v2-S (7372 MiB, core=1014 MiB) -> should stay lean mmap
        const bool poco_s_15k = qc::should_activate_android_quanta_pool(
            11264ULL * MiB, 6092ULL * MiB, 7372ULL * MiB, 1014ULL * MiB, 45ULL * MiB, "hyperos_miui");
        // Samsung S24 Ultra (One UI 12 GB, MemAvail=6092 MiB, Qwen4-35B v2-M 7980 MiB, core=1014 MiB) -> lean mmap (zero regression!)
        const bool s24u_m_15k = qc::should_activate_android_quanta_pool(
            11400ULL * MiB, 6092ULL * MiB, 7980ULL * MiB, 1014ULL * MiB, 45ULL * MiB, "oneui");
        // 8 GB phone (any OEM, 7.2 GiB model) -> MUST activate QuantaPool
        const bool dev8g_s = qc::should_activate_android_quanta_pool(
            7600ULL * MiB, 3600ULL * MiB, 7372ULL * MiB, 1014ULL * MiB, 45ULL * MiB, "aosp");
        // 16 GB phone (any OEM, 9.05 GiB model) -> MUST stay Full-RAM mmap (zero overhead)
        const bool dev16g_m = qc::should_activate_android_quanta_pool(
            15500ULL * MiB, 10500ULL * MiB, 9268ULL * MiB, 1014ULL * MiB, 45ULL * MiB, "hyperos_miui");

        CHECK(poco_m_15k == true,  "POCO X7 Pro HyperOS 12GB + 9.05 GiB @ 15K -> QuantaPool ON");
        CHECK(poco_s_15k == false, "POCO X7 Pro HyperOS 12GB + 7.20 GiB @ 15K -> lean mmap");
        CHECK(s24u_m_15k == false, "S24 Ultra One UI 12GB + 7.80 GiB @ 15K -> lean mmap (0%% regression)");
        CHECK(dev8g_s    == true,  "8 GB Android + 7.20 GiB -> QuantaPool ON");
        CHECK(dev16g_m   == false, "16 GB Android + 9.05 GiB -> Full-RAM mmap");
    }

    std::printf("\n=== [4/6] Laptop Max-Mode PL2 Thermal Guard (#71) ===\n");
    {
        const int max_93c = qc::PowerGovernor::compute_adaptive_laptop_duty_pct(100, 5, 93.0, 0.0, false);
        const int max_98c = qc::PowerGovernor::compute_adaptive_laptop_duty_pct(100, 5, 98.0, 0.0, false);
        const int bal_86c = qc::PowerGovernor::compute_adaptive_laptop_duty_pct(100, 4, 86.0, 0.0, false);
        CHECK(max_93c == 100, "Laptop Max @ 93 C (normal Intel PL2 burst) -> duty=100%% (got %d%%)", max_93c);
        CHECK(max_98c < 100 && max_98c >= 65, "Laptop Max @ 98 C (safety ceiling) -> duty=%d%%", max_98c);
        CHECK(bal_86c < 100, "Laptop Balanced @ 86 C still throttles gently -> duty=%d%%", bal_86c);
    }

    std::printf("\n=== [5/6] Hard Thinking Budget JSON Resolution ===\n");
    {
        auto parse_budget = [](const char * js) -> int {
            qc::Json j;
            qc::JsonParser parser(js);
            if (!parser.parse(j)) return -1;
            return qc::QuantaHttpServer<qc::Qwen4ExpEngine>::resolve_thinking_budget(j);
        };
        CHECK(parse_budget(R"({"thinking_budget": 1024})") == 1024, "top-level thinking_budget=1024");
        CHECK(parse_budget(R"({"thinking_budget_tokens": 768})") == 768, "llama-server thinking_budget_tokens=768");
        CHECK(parse_budget(R"({"reasoning_budget_tokens": 1536})") == 1536, "reasoning_budget_tokens=1536");
        CHECK(parse_budget(R"({"thinking": {"type":"enabled","budget_tokens": 2048}})") == 2048, "Anthropic thinking.budget_tokens=2048");
        CHECK(parse_budget(R"({"reasoning": {"max_tokens": 512}})") == 512, "OpenRouter reasoning.max_tokens=512");
        CHECK(parse_budget(R"({"chat_template_kwargs": {"thinking_budget": 4096}})") == 4096, "chat_template_kwargs.thinking_budget=4096");
        CHECK(parse_budget(R"({"thinking_budget": 1e30})") == 1048576, "huge float thinking_budget clamped safely");
        CHECK(parse_budget(R"({"thinking_budget": 0})") == 0, "thinking_budget=0 (unlimited)");
        CHECK(parse_budget(R"({})") == 0, "absent thinking_budget -> 0 (unlimited)");
    }

    std::printf("\n=== [6/6] GPU Vendor Classification + Live Vulkan Plain8/TVQ2-DP4A Canary ===\n");
    {
        CHECK(qc::AdrenoVk::is_mali_or_xclipse_gpu(0x13B5u, "Mali-G720 MC7", true, true),
              "ARM Mali-G720 (0x13B5) classified as Mali/Xclipse");
        CHECK(qc::AdrenoVk::is_mali_or_xclipse_gpu(0x144Du, "Samsung Xclipse 940", true, true),
              "Samsung Exynos Xclipse 940 (0x144D) classified as Mali/Xclipse");
        CHECK(qc::AdrenoVk::is_mali_or_xclipse_gpu(0x1002u, "AMD RDNA Mobile", true, true),
              "Android AMD integrated GPU (0x1002) classified as Xclipse");
        CHECK(!qc::AdrenoVk::is_mali_or_xclipse_gpu(0x1002u, "AMD Radeon 780M Graphics", true, false),
              "Desktop/Laptop AMD Radeon 780M iGPU NOT misclassified as mobile Xclipse");
        CHECK(!qc::AdrenoVk::is_mali_or_xclipse_gpu(0x5143u, "Adreno (TM) 750", true, true),
              "Qualcomm Adreno 750 (S24 Ultra) untouched (0%% regression)");

        qc::AdrenoVk vk;
        if (vk.init(/*create_compute_pipelines=*/true, /*force_fp32=*/true) && vk.tarkh_ready()) {
            double p8_err = -1.0, tvq_err = -1.0;
            const bool ok = vk.run_mobile_prefill_self_test(&p8_err, &tvq_err);
            CHECK(ok && p8_err >= 0.0 && p8_err < 1e-2 && (!vk.tarkh_tvq_active() || (tvq_err >= 0.0 && tvq_err < 1e-3)),
                  "Live Vulkan prefill canary on %s (vendor=0x%04x, p8_err=%.2e, tvq2_dp4a=%s err=%.2e)",
                  vk.device_name().c_str(), vk.vendor_id(), p8_err,
                  vk.tarkh_tvq_active() ? "on" : "off", tvq_err);
            vk.shutdown();
        } else {
            std::printf("  [SKIP] No live Vulkan compute GPU on this host (headless CI)\n");
        }
    }

    if (g_fails == 0) {
        std::printf("\nALL v2.5.3 MULTI-SOC ADAPTATION TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\nFAILED: %d check(s) failed.\n", g_fails);
    return 1;
}
