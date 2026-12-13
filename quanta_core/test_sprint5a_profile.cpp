// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
// Sprint-5A Unit & Verification Suite:
//   1. x86_64 Physical-Core SMT Auto-Deduplication (pool.hpp)
//   2. 0-ULP Bias-Corrected vpdpbusd Algebraic Parity & tvq_avx2_sum_s8 across ALL 7 TvqCodes
//   3. 50 ms Capability Probe + Live 2 ms 0-ULP Vulkan GPU Canary + Forced-Canary-Fail Silent Fallback
#include "pool.hpp"
#include "tarkh_fmt.hpp"
#include "tarkh_device_profile.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

static std::pair<int, int> read_pkg_core(int cpu) {
    int pkg = 0, core = -1;
    std::ifstream fp("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id");
    std::ifstream fc("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id");
    if (fp) fp >> pkg;
    if (fc) fc >> core;
    return { pkg, core };
}

// Software bit-exact model of x86 vpdpbusd(u8_w = w^0x80, s8_x) - 128*sum_x
static int64_t vpdpbusd_model_dot(const int8_t * w, const int8_t * x, size_t n) {
    int32_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t wu = static_cast<uint8_t>(w[i]) ^ 0x80u; // w + 128 in [0, 255]
        acc += static_cast<int32_t>(wu) * static_cast<int32_t>(x[i]);
    }
    int64_t sx = 0;
    for (size_t i = 0; i < n; ++i) sx += static_cast<int64_t>(x[i]);
    return static_cast<int64_t>(acc) - 128LL * sx;
}

int main() {
    int fails = 0;

    // -------------------------------------------------------------------------
    // TEST 1: x86_64 Physical-Core SMT Auto-Deduplication
    // -------------------------------------------------------------------------
    std::printf("=== [1/3] Physical-Core SMT Auto-Deduplication (pool.hpp) ===\n");
    const auto topo = qc::detect_cpu_topology();
    const auto fast0 = qc::detect_fast_cpus(0);
    const auto fast4 = qc::detect_fast_cpus(4);
    const auto fast_all = qc::detect_fast_cpus(topo.logical_threads);

    std::printf("  topology: physical_cores=%d logical_threads=%d fast_physical_cores=%d\n",
                topo.physical_cores, topo.logical_threads, topo.fast_physical_cores);
    std::printf("  detect_fast_cpus(0) -> %zu CPUs:", fast0.size());
    std::set<std::pair<int, int>> uniq;
    bool dup_found = false;
    for (int c : fast0) {
        auto pc = read_pkg_core(c);
        std::printf(" cpu%d(p%d:c%d)", c, pc.first, pc.second);
        if (pc.second >= 0 && !uniq.insert(pc).second) dup_found = true;
    }
    std::printf("\n");

    const bool smt_ok =
#if defined(__x86_64__) || defined(__i386__)
                        !dup_found &&
                        static_cast<int>(fast0.size()) == topo.physical_cores &&
#else
                        static_cast<int>(fast0.size()) == topo.fast_physical_cores &&
                        topo.physical_cores == topo.logical_threads &&
#endif
                        static_cast<int>(fast4.size()) == std::min(4, topo.fast_physical_cores) &&
                        static_cast<int>(fast_all.size()) == topo.logical_threads;
    if (!smt_ok) ++fails;
    std::printf("  [%s] SMT dedup: fast(0)=%zu == phys=%d (dup=%d), fast(4)=%zu, explicit fast(%d)=%zu\n",
                smt_ok ? "PASS" : "FAIL", fast0.size(), topo.physical_cores, dup_found ? 1 : 0,
                fast4.size(), topo.logical_threads, fast_all.size());

    // -------------------------------------------------------------------------
    // TEST 2: tvq_avx2_sum_s8 & 0-ULP VNNI Bias-Corrected Dot Identity (All 7 Codes)
    // -------------------------------------------------------------------------
    std::printf("\n=== [2/3] x86 Runtime ISA + 0-ULP VNNI Bias-Correction & All 7 TVQ Codes ===\n");
    std::printf("  detect_runtime_cpu_isa() = %s | short_isa() = %s | active_isa() = %s\n",
                qc::detect_runtime_cpu_isa(), qc::short_isa(), qc::active_isa());

    std::mt19937 rng(20260414);
    std::uniform_int_distribution<int> i8_full(-128, 127);
    std::uniform_int_distribution<int> i8_sym(-127, 127);

#if defined(__AVX2__)
    // Verify tvq_avx2_sum_s8 across edge lengths and extreme values (-128, +127, random)
    bool sum_ok = true;
    for (size_t n : { size_t(32), size_t(64), size_t(256), size_t(2048), size_t(8192), size_t(2051) }) {
        std::vector<int8_t> x(n);
        for (size_t i = 0; i < n; ++i) x[i] = static_cast<int8_t>(i8_full(rng));
        if (n >= 32) { x[0] = -128; x[1] = 127; x[31] = -128; }
        int64_t ref = 0;
        for (int8_t v : x) ref += static_cast<int64_t>(v);
        const int64_t got = qc::tarkh::detail::tvq_avx2_sum_s8(x.data(), n);
        if (got != ref) { sum_ok = false; std::printf("  FAIL sum_s8 n=%zu ref=%lld got=%lld\n", n, (long long)ref, (long long)got); }
    }
    if (!sum_ok) ++fails;
    std::printf("  [%s] tvq_avx2_sum_s8 exact 0-diff across edge sizes & [-128..127]\n", sum_ok ? "PASS" : "FAIL");
#endif

    // Verify scalar vs SIMD (AVX2 / runtime VNNI) AND vpdpbusd algebraic model across all 7 TvqCodes
    const qc::tarkh::TvqCode all_codes[] = {
        qc::tarkh::TvqCode::TVQ2, qc::tarkh::TvqCode::TVQ2p5, qc::tarkh::TvqCode::TVQ3, qc::tarkh::TvqCode::TVQ4,
        qc::tarkh::TvqCode::STVQ2_4D, qc::tarkh::TvqCode::STVQ1p75_4D, qc::tarkh::TvqCode::TVQ1p5_4D
    };
    for (auto code : all_codes) {
        const auto & sp = qc::tarkh::tvq_code_spec(code);
        const int N = 32, K = 512, B = 5;
        std::vector<int8_t> cb(sp.cb_bytes);
        for (auto & c : cb) c = static_cast<int8_t>(i8_sym(rng));
        cb[0] = -127; cb[1] = 127;
        std::vector<uint16_t> sr(N, qc::tarkh::f32_to_f16_rne(0.5f));

        std::vector<uint8_t> packed;
        if (qc::tarkh::tvq_is_4d(code)) {
            const size_t n_kb = (size_t)(K / sp.k_block);
            packed.resize((size_t)(N / 4) * n_kb * (size_t)sp.strip_step);
            for (auto & b : packed) b = static_cast<uint8_t>(rng() & 0xFFu);
        } else {
            std::vector<uint8_t> idx((size_t)N * (size_t)(K / sp.dim));
            for (auto & v : idx) v = static_cast<uint8_t>(rng() % (unsigned)sp.Kc);
            qc::tarkh::pack_tvq_from_indices(code, N, K, idx.data(), packed);
        }

        qc::tarkh::TarkhVqMatrixView view{};
        view.code = code; view.N = N; view.K = K; view.unit = 0.025f;
        view.packed = packed.data();
        view.codebook = cb.data();
        view.s_row = sr.data();

        std::vector<qc::tarkh::QuantInputA8> xqs(B);
        std::vector<const int8_t *> raw_x(B);
        for (int b = 0; b < B; ++b) {
            xqs[b].K = K; xqs[b].scale = 0.05f;
            xqs[b].q.resize(K);
            for (int k = 0; k < K; ++k) xqs[b].q[k] = static_cast<int8_t>(i8_sym(rng));
            if (view.is_2d()) {
                xqs[b].q_tvq2d.resize(K);
                qc::tarkh::deinterleave_tvq2d(xqs[b].q.data(), xqs[b].q_tvq2d.data(), K);
                xqs[b].has_tvq2d = true;
                raw_x[b] = xqs[b].q_tvq2d.data();
            } else {
                raw_x[b] = xqs[b].q.data();
            }
        }

        std::vector<int64_t> out_s((size_t)B * N), out_v((size_t)B * N);
        qc::tarkh::matmul_tvq_i64(view, raw_x.data(), B, out_s.data(), true);
        qc::tarkh::matmul_tvq_i64(view, raw_x.data(), B, out_v.data(), false);

        // Also check vpdpbusd algebraic model against decoded weights
        std::vector<int8_t> dec_w((size_t)N * K);
        for (int r = 0; r < N; ++r) qc::tarkh::decode_tvq_row_i8(view, r, dec_w.data() + (size_t)r * K);
        int64_t max_sv = 0, max_vnni_alg = 0;
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < N; ++r) {
                const int64_t ds = out_s[(size_t)b * N + r];
                const int64_t dv = out_v[(size_t)b * N + r];
                const int64_t dm = vpdpbusd_model_dot(dec_w.data() + (size_t)r * K, xqs[b].q.data(), (size_t)K);
                max_sv       = std::max<int64_t>(max_sv,       std::llabs(ds - dv));
                max_vnni_alg = std::max<int64_t>(max_vnni_alg, std::llabs(ds - dm));
            }
        }
        const bool ok = (max_sv == 0 && max_vnni_alg == 0);
        if (!ok) ++fails;
        std::printf("  [%s] %-12s B=%d | scalar-simd=%lld | scalar-vpdpbusd_model=%lld\n",
                    ok ? "PASS" : "FAIL", sp.name, B, (long long)max_sv, (long long)max_vnni_alg);
    }

    // -------------------------------------------------------------------------
    // TEST 3: Capability Probe + Live 2 ms 0-ULP GPU Canary + Forced-Fail Fallback
    // -------------------------------------------------------------------------
    std::printf("\n=== [3/3] Startup Capability Probe + Live 2 ms 0-ULP Vulkan GPU Canary ===\n");
    const auto p_live = qc::probe_device_profile(/*run_canary=*/true, /*force_vk=*/false);
    std::printf("  LIVE PROBE: profile=%s isa=%s cores=%dP/%dT mem=%llu/%llu MiB\n",
                p_live.silicon_profile_str(), p_live.cpu_isa.c_str(),
                p_live.physical_cores, p_live.logical_threads,
                (unsigned long long)p_live.mem_avail_mib, (unsigned long long)p_live.mem_total_mib);
    std::printf("  LIVE GPU  : name=\"%s\" vendor=%s drv=%s sg=%u dp4a=%d bda=%d uma=%d ssbo=%lluMiB\n",
                p_live.gpu_name.c_str(), p_live.gpu_vendor_hex().c_str(), p_live.gpu_driver_ver_str.c_str(),
                p_live.subgroup_size, p_live.dp4a_hw ? 1 : 0, p_live.has_bda ? 1 : 0,
                p_live.is_uma ? 1 : 0, (unsigned long long)p_live.max_ssbo_mib);
    std::printf("  LIVE CANARY: ran=%d pass=%d canary_ms=%.3f probe_ms=%.1f reason=%s\n",
                p_live.vk_canary_ran ? 1 : 0, p_live.vk_canary_pass ? 1 : 0,
                p_live.canary_ms, p_live.probe_ms, p_live.vk_fallback_reason.c_str());

    const bool prof_ok = (p_live.silicon_profile == qc::TarkhSiliconProfile::VK_DISCRETE_VRAM ||
                          p_live.silicon_profile == qc::TarkhSiliconProfile::VK_ADRENO_WAVE64_UMA ||
                          p_live.silicon_profile == qc::TarkhSiliconProfile::VK_RDNA_WAVE32_UMA ||
                          p_live.silicon_profile == qc::TarkhSiliconProfile::VK_INTEL_XE_UMA);
    const bool live_ok = p_live.vk_available && p_live.dp4a_hw && p_live.has_bda &&
                         p_live.subgroup_size >= 32u && p_live.vk_canary_ran && p_live.vk_canary_pass &&
                         prof_ok && p_live.vk_fallback_reason == "none";
    if (!live_ok) ++fails;
    std::printf("  [%s] Live GPU canary & %s classification\n", live_ok ? "PASS" : "FAIL", p_live.silicon_profile_str());

    // Forced canary failure -> silent CPU fallback with ZERO crash!
    ::setenv("TARKH_TEST_FORCE_CANARY_FAIL", "1", 1);
    const auto p_fail = qc::probe_device_profile(/*run_canary=*/true, /*force_vk=*/false);
    ::unsetenv("TARKH_TEST_FORCE_CANARY_FAIL");
    const bool fb_ok = p_fail.vk_canary_ran && !p_fail.vk_canary_pass && !p_fail.vk_eligible &&
                       p_fail.silicon_profile == qc::default_cpu_silicon_profile() &&
                       p_fail.vk_fallback_reason == "canary_forced_fail_env";
    if (!fb_ok) ++fails;
    std::printf("  [%s] Forced canary failure -> silent CPU fallback: profile=%s reason=%s\n",
                fb_ok ? "PASS" : "FAIL", p_fail.silicon_profile_str(), p_fail.vk_fallback_reason.c_str());

    // Law #1 / Law #3 Auto-Routing Policy Check:
    //   - VK_DISCRETE_VRAM (uma=0) -> auto vk-decode ON
    //   - VK_ADRENO_WAVE64_UMA (uma=1, arm64_i8mm) -> auto hybrid (CPU i8mm decode + Vulkan prefill)
    {
        qc::TarkhDeviceProfile d_gpu{};
        d_gpu.vk_eligible = true;
        d_gpu.is_uma = false;
        d_gpu.silicon_profile = qc::TarkhSiliconProfile::VK_DISCRETE_VRAM;
        std::string r_dgpu;
        const bool dgpu_ok = d_gpu.should_auto_vk_decode(8700ULL << 20, &r_dgpu) && r_dgpu == "none";

        qc::TarkhDeviceProfile a_uma{};
        a_uma.vk_eligible = true;
        a_uma.is_uma = true;
        a_uma.cpu_isa = "arm64_i8mm";
        a_uma.silicon_profile = qc::TarkhSiliconProfile::VK_ADRENO_WAVE64_UMA;
        std::string r_adreno;
        const bool adreno_ok = !a_uma.should_auto_vk_decode(8300ULL << 20, &r_adreno) &&
                               r_adreno == "adreno_uma_prefer_hybrid_cpu_i8mm";

        const bool route_ok = dgpu_ok && adreno_ok;
        if (!route_ok) ++fails;
        std::printf("  [%s] Law #1/#3 auto-routing: dGPU=%d (%s), AdrenoUMA=%d (%s)\n",
                    route_ok ? "PASS" : "FAIL", dgpu_ok ? 1 : 0, r_dgpu.c_str(),
                    adreno_ok ? 1 : 0, r_adreno.c_str());
    }

    std::printf("\n=== SPRINT-5A UNIT TEST RESULT: %s (fails=%d) ===\n", fails == 0 ? "ALL PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
