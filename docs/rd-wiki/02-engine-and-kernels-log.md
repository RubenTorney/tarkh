# 02 — Engine & Kernels Experiment Log (Waves 7 → v1.3b)

Complete ledger of everything implemented and measured in `quanta_core` — **both verified wins and dead ends** so we never spin in circles.

---

## Verified Wins (Keep & Build On)

| Wave / Commit | Optimization | Measured Gain | Notes |
|---|---|---|---|
| **Wave 8–10** | Native `quanta_core` Qwen4Exp engine (`Q4PACK4R` 4-row prepack, `__fp16` 30 MiB DeltaNet state, zero-60MB-copy spec verify, lazy `pread` PLE + `PleRowCache`) | `18.5 tok/s` `B=1` on S24 Ultra, `0.06s` boot, `-5.36 GiB` active RAM from lazy PLE | Foundation of Tarkh `v1.2.0` |
| **Wave 11–12** | Explicit `RssAnon` Dense Pinning + Fixed-Budget Clock-LRU Expert Slab + `POSIX_FADV_DONTNEED` + `Prefetch2L-ML8-v2` (2-layer lookahead predictor) | Immune to Android `kswapd` page-cache eviction; runs 15B–35B MoE even on 6 GB S20 FE (`0` OOM) | Essential for mobile stability |
| **Wave 12** | ARM64 **T-MAC g=2 16-row `vqtbl1q` LUT** for `Q2_0_SYM` (`{-3,-1,+1,+3}`) | **`1.7×–1.8×` faster** MoE compute when RAM-resident (`>=75%` pool residency), `0` extra RAM | Disable on `<75%` flash-streaming (repack overhead hurts ~25% on misses) |
| **Wave 12.4** | Two-Stage **Hot-32K `lm_head`** (`--hot-head-tau 4.5`) | Lossless `lm_head` speedup + evicts cold vocab tail (`~200 MiB`) | Active on `MiniCPM5`; check parity on `Qwen4` (248K vocab!) |
| **`v1.3a` (`e6d9eb1`)** | **Parallel Batched F32 Router (`dot_f32_f32_4r_bn`)** + parallel prefill stages + zero-spill ARM64 `T-MAC`/`i8mm` + AVX2-256 `Q2_0` + 2-Pass Fused GQA-4x | **Rock Station `pp256`: `35.99 → 48.69 tok/s` (`+35.3%`)**; **S24U `MiniCPM5 pp529`: `+8.3%`** (`39.68→42.97`); **S24U `Qwen4 pp553`: `+10.5%`** (`36.55→40.40`) | `0.0000e+00` bit-exact `B=1 == B>=2` on x86-64! F32 router was **23.4%** of `MiniCPM5 pp256`! |
| **`v1.3a` (`e6d9eb1`)** | **`MiniCPM5` Partial-Prefix LCP KV Reuse** (`prepare_prompt_kv_cache` + `truncate_pos`) | **S24U Turn 2 TTFT (`<think>` stripped): `7,624 ms → 597 ms` (`12.78×` faster!)**; `Hybrid8L` `38.39s → 2.44s` (`15.7×`!) | Bit-exact (`0.00e+00`), resets `suffix_` cleanly |
| **`v1.3a` (`e6d9eb1`)** | **Full OpenAI / llama.cpp Sampling Parity** (`repeat_penalty`, `frequency_penalty`, `presence_penalty`, `logit_bias`, 64-bit `seed`) | `O(1)` sorted override merge (zero 248K buffer copies); 100% deterministic `seed` parity | Unlocks OpenCode / Cline / agent tool-calling parity |
| **`v1.3b` (`17c0f1f`)** | **`Qwen4` 33 MiB Dual In-RAM Recurrent Prefix Checkpoints** (`q4_prompt_ckpt_` at `<|im_start|>` + `q4_sys_ckpt_` at `<|im_end|>` + 8 KB EAGLE-3 sync) | **S24 Ultra LIVE: Multi-turn `<think>`-stripped TTFT `8,888 → 688 ms` (`12.91×`!)**; **Brand-new chat same system prompt `7,725 → 659 ms` (`11.73×`!)** (`exact=True`!) | **100% character-for-character exact** on both S24 Ultra & Rock Station; immune to BPE merges! |
| **`v1.3b` (`17c0f1f`)** | **`MiniCPM5` Zero-Padding Multi-Pool Exact-Stride LRU** (`SizePool` per quant class + per-pool pin/prefetch deadlock proof) + `am kill-all` RAM purge (`bin/tarkh-usb-boost.sh`) | **S24 Ultra LIVE (`Hybrid8L`, 5.74 GiB)**: **`4,320/4,320` slots (100% RAM-resident, `0 kB` VmSwap, T-MAC ON)** → Math **`7.17 → 24.13 tok/s` (`3.37×`!)**, FR Chat **`23.29 tok/s`**, Cold `pp648` **`37.89 tok/s` (`2.24×`)**, Multi-turn LCP **`16.4×`**! | `math_exact=True & code_exact=True` across `0 / 1800 / 2800 / 4800 / 6200 MiB` |
| **`v1.3b` (`17c0f1f`)** | **`MiniCPM5` Adaptive Suffix Burst** (`mlen>=8` probe, `8→16→24` ramp on `>=60%` hit, 12-step cooldown on `<3` hit) | Cuts false-positive math drafts **93%** (`107 → 8` CPU / `107 → 16` S24U), keeps `23.45 tok/s` (`95/127 = 74.8%` acc) on code edits at `0 MiB` RAM | Verified live on S24 Ultra & Rock Station |
| **`v1.3c` (R&D Proof)** | **Vulkan KGSL `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_CACHED \| HOST_COHERENT` Non-Swappable UMA Slab** (`bench_vk_uma_arm64` on S24 Ultra) | Locked **`6.00 GiB` non-swappable (`RssAnon=8 MB`, `VmSwap=0 kB`)** with **`1.40 GiB` spare**; **6T CPU NEON read BW = `22.29–30.25 GB/s` (`+12%`–`+18.3%` FASTER than `malloc()`!)** | Zero-copy hardware coherent (`non_coherent=0`) with Adreno 750 GPU! |
| **`v1.3f` (`VkLockedSlabPool`)** | **Production `VkLockedSlabPool` in `adreno_vk.hpp` + `MiniCpm5ExpertSlabCache` + `Qwen4ExpertSlabCache` + `RssAnonPinArena` (`--vk-lock` default ON on Android)** | **S24U LIVE**: `MiniCPM5-Hybrid4L` **`vk_lock=5,233M` (`RssAnon 5,246 → 214M`, `-95.9%`!)**, `Hybrid8L` **`vk_lock=5,876M` (`214M` anon, `0` swap!)**, `Qwen4-256E-Unpruned (15.4G)` **`vk_lock=6,064M` (`142M` anon, `10.60 tok/s` Python + MTP!)** | `256 MiB` KGSL chunks + `750 MiB` `MemAvailable` safety guard + automatic `posix_memalign` fallback |
| **`v1.3h` (Agentic Server)** | **Native OpenAI `tools` + `tool_calls` in `http_server.hpp`** (Hermes JSON, Qwen4 `<function=...>`, MiniCPM5 `<function name=...><![CDATA[...]]>`, bare JSON fallback gated by `allowed_tool_names`) | Unlocks **native agentic tool-calling (`shell`/`bash`, `write`, `webfetch`)** in **OpenCode, Claude Code, Cline, Roo Code** directly over USB-C fixed port `:8080`! | Verified via `test_kernels` Test #25 + live S24 Ultra OpenCode runs |
| **`v1.3j`–`v1.3k` (MSA2 + Native QSA + 2D Parallel Attn)** | **`MiniCPM5` `--kv-k8v4` (`2.46×` smaller KV) + MiniMax MSA2 `--kv-sparse-k 64`** (`B=16`, `C=4 AvgPool`, Exp-Free Max-Max, packed 32b order-preserving Top-k, 4-tok prefill query micro-group pooling) + **`Qwen4` Native 40-Tensor QSA Indexer (`5.3 MiB` @ 16K) + 2D `B × n_groups` parallel full-attn** + `prompt_per_second` in `/v1/chat/completions` | **S24 Ultra LIVE `MiniCPM5-Hybrid8L`**: 8K **`4.86 → 14.12 t/s` (`2.91×`!), `450s → 225s` (`2.00×`)**, **16K `pp=30.1 / tg=15.69 t/s` (`3.23×` vs 8K FP16!)**, **32K (`25,363 tok`, `5%` KV) `pp=28.8 / tg=12.84 t/s`**, **100% Needle PASS (8K/16K/32K)**! **S24 Ultra LIVE `Qwen4-256E-Unpruned + Dec-7 MTP`**: **8K QSA `5.82 → 7.02 t/s` (`+20.6%`), `pp 25.1 → 27.3`**, **16K QSA `pp=28.0 / tg=6.56 t/s`** (faster @ 16K than 8K Dense!), **100% Needle PASS**! **5-Prompt Live**: `MiniCPM5-H8L 8.8/10 @ 17.14 t/s`, `Qwen4-256E+MTP 8.9/10 @ 9.34 t/s`! | `test_kernels` **26/26 PASS** (0 warnings); AVX2+FMA & ARM64 NEON `SDOT` parity; auto-wired in `EngineProcess.kt`! |

---

## Dead Ends & Traps (Do NOT Repeat!)

1. **Neural `B=4` Speculative Verify on `MiniCPM5` (`K=16` experts/token)**:
   - *Why it failed*: `MiniCPM5` activates **16 experts per token** (vs 8 on Qwen4). Verifying `B=4` random chat tokens expands unique experts from `16` to **`~52–58` (`3.4×` more MoE weight traffic!)**, making `DSpark` and `EAGLE-3` **slower** than `B=1` on general chat (`0.7×–0.9×`).
   - *Lesson*: On `K=16` high-fanout MoE, ONLY use speculative verification when acceptance is massive (`>=60–90%` long bursts via **Adaptive Suffix** on code edits) OR if you ever achieve `>=4` accepted tokens per verify!
2. **Uniform Worst-Case `slot_stride_` on Mixed-Quant Hybrid MoE (`Hybrid4L` / `Hybrid8L`)**:
   - *Why it failed*: One `Q4_K`/`Q6_K` layer doubled the slot stride for all 19 `Q2_0` layers (`1.95 MiB` vs `0.94 MiB`), wasting 2.0 GiB of RAM and tripping `<80%` residency which silently disabled T-MAC!
   - *Fixed in `17c0f1f`*: Multi-Pool exact-stride `SizePool`s + per-pool `pool_num_slots(l) / 2` pin cap!
3. **Ignoring `MemAvailable` on Busy Everyday Android Phones (`safe_unclamped` trap)**:
   - *Why it failed*: Forcing `5.9 GiB` RssAnon when Instagram/Telegram/GMS leave `~4.7 GiB` free pushes `1.3 GiB` into ZRAM -> `2.3×` slowdown!
   - *Next fix*: Dynamic Live `VmSwap` Watermark Guard + Foreground Service priority + Vulkan `HOST_CACHED` test.
4. **Calling `std::vector` `thread_local` resized only on main thread inside `pool_.parallel_steal`**:
   - Causes instant `SIGSEGV` (`nullptr + offset`) on worker threads! Always allocate scratch buffers as member vectors or size inside worker lambda.
5. **Pre-packing (`--prepack`) master training GGUFs on Rock Station**:
   - `Q4PACK4R` mutates `Q4_0` dense tensors in-place into `TileQ4_0_4r` layout which Python `DequantBridge` cannot read! Always keep master GGUFs unpacked for Python training and only `--prepack` release/phone copies.
6. **Back-to-back uncooled S24 Ultra A/B benchmarks**:
   - Snapdragon 8 Gen 3 drops `cpu7` from `3.398 GHz → 2.035 GHz` above `75°C` (`-40%` speed!). Always check `thermal_zone4/temp` (`<55°C`) and `cpu7/cpufreq/scaling_cur_freq` before benchmarking.
