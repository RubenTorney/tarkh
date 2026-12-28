<p align="center">
  <img src="docs/screenshots/app-icon.png" width="84" alt="Tarkh Monochrome App Icon" />
</p>

<h1 align="center">Tarkh v2.4.3 - Native On-Device AI Engine, Mobile, Desktop &amp; Raspberry Pi 5</h1>

<p align="center">
  <strong>English</strong> ·
  <a href="docs/i18n/fr/README.md">Français</a> ·
  <a href="docs/i18n/zh-CN/README.md">简体中文</a> ·
  <a href="docs/i18n/zh-TW/README.md">繁體中文</a> ·
  <a href="docs/i18n/ja/README.md">日本語</a> ·
  <a href="docs/i18n/ko/README.md">한국어</a> ·
  <a href="docs/i18n/es/README.md">Español</a> ·
  <a href="docs/i18n/pt/README.md">Português</a> ·
  <a href="docs/i18n/ru/README.md">Русский</a> ·
  <a href="docs/i18n/de/README.md">Deutsch</a> ·
  <a href="docs/i18n/it/README.md">Italiano</a> ·
  <a href="docs/i18n/vi/README.md">Tiếng Việt</a> ·
  <a href="docs/i18n/id/README.md">Bahasa Indonesia</a> ·
  <a href="docs/i18n/th/README.md">ไทย</a> ·
  <a href="docs/i18n/hi/README.md">हिन्दी</a> ·
  <a href="docs/i18n/ar/README.md">العربية</a>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v2.4.3 Android APK"/></a>
  <a href="#installing-tarkh-on-iphone--ipad-ipa"><img src="https://img.shields.io/badge/iPhone%20%2F%20iPad-Unsigned%20.ipa%20Release-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS .ipa"/></a>
  <a href="docs/DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="https://github.com/RubenTorney/tarkhos"><img src="https://img.shields.io/badge/TarkhOS%20v0.2-Pi%205%20Bare--Metal-2D6A4F?style=for-the-badge&logo=raspberrypi&logoColor=white" alt="TarkhOS v0.2 Raspberry Pi 5"/></a>
  <a href="docs/FAQ.md"><img src="https://img.shields.io/badge/FAQ-Tiers%20%C2%B7%20Drafters%20%C2%B7%20iOS%20.ipa-18181B?style=for-the-badge" alt="Tarkh FAQ"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20Downloads-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 104K+ Downloads"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"Bring frontier-class local intelligence to the phone in your pocket and the desk in front of you: no discrete GPU, no cloud, no DGX B200 required."***

**Tarkh v2.4.3** is an open-source, zero-dependency C++20 local AI inference engine (`quanta_core`) and multi-device ecosystem built around the self-contained **`.tarkh` (`TARKH001`)** hardware-prepacked weight format, running **0%-pruned 35B MoE, 26.1B looped reasoning, and 15B MoE models** natively offline on **Android**, **iPhone / iPad (`.ipa`)**, **Raspberry Pi 5 (Stock OS & [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**, and **Tarkh Desktop (Linux / macOS / Windows / Pi 5)**. New to Tarkh? Read **[docs/FAQ.md](docs/FAQ.md)** for a clear guide to `S/M/L/XL` tiers, `qwen4_ple.tarkh`, lossless speculative drafters, `256K` context, and 2-minute iPhone `.ipa` installation, or see our **[Run Qwen 4 (35B) on phone: full benchmark guide](https://rubentorney.com/blog/en/ia-locale-smartphone-tarkh-limites-materiel.html)** covering real mobile hardware limits, RAM budgets, and multi-context measurements. *(Interactive **Tarkh CLI**: **To Be Announced (TBA)** for a future release.)*

<p align="center">
  <img src="reports/v2/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.4.3 Unified Local Inference Ecosystem (Tarkh CLI: To Be Announced)" /><br/>
  <sub><i>Note: Interactive <b>Tarkh CLI</b> shown in the ecosystem overview is <b>To Be Announced (TBA)</b>, deferred from the v2.0 release to return in a later update.</i></sub>
</p>

---

## What's New in Tarkh v2.4.3 (`K4V4 + Adaptive BinKV-Q4`, RAM-Aware `MFlashKV v3.2`, Onboarding, Google Play Ready & TarkhOS v0.2)

- **Zero-Opt-In Native `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` + RAM-Aware Zero-Write SSD Hot-Pool Auto-Sizing**: Wired automatically by default across `quanta_app` (`EngineProcess.kt`), `tarkh_desktop`, and `TarkhOS v0.2` (`tarkhos-console`) for `Qwen4-35B-A3B` and `MiniCPM5-15B-A2.5B`. Cuts KV RAM by **`-28.1%` to `-28.3%`** (`70.6 -> 50.6 MiB` on `Qwen4-35B`, `99.8 -> 71.8 MiB` on `MiniCPM5-15B`) with **`3/3` exact needles and 100% identical SHA-256 outputs**. Automatically keeps `6-12 GB` phones and `8 GB` Pi 5 strictly lean (`~60-112 MiB`) while scaling lazy RAM hot pools up to `512 MiB` on `16 GB` Pi 5 / Macs (`>64K` Qwen4 & `>32K` MiniCPM5 with **`0 bytes` written to SSD**) and `1024 MiB` on `24+ GB` desktops (`>128K` zero-write SSD)!
- **ARM64 4D-VQ & Full AVX2 Vectorized Kernels + `PowerGovernor` Mode 8**: Vectorized `sigmoid`/`silu` DeltaNet + FlashAttn on x86_64 AVX2, ARM64 DOTPROD `4D-VQ L1-Deq B>=4` (`0-ULP` parity), automatic SBC auto-cooling on Stock Raspberry Pi OS (zero `80 C` throttle cliffs across 20 runs), and automatic `/run/tarkhos/thermal_status.json` detection in `PowerGovernor` (`mode=8`, `sleep=0.0ms`) so `quanta_core` coordinates cleanly with `TarkhOS v0.2`'s `tarkhos-thermd` daemon.
- **Lossless Defaults Enforced (Law #1)**: `Inkling-2-Mini` keeps exact 3-pass loop prefill by default (`3/3` exact needles on both S24 Ultra and Pi 5; `+11.5%` prefill speedup on S24 Ultra at `0.5K`), while `--loop-prefill-passes 2` and `--moe-coprune 12` (reaching **`86.49 tok/s`, `pk 95.10`** on S24 Ultra and **`32.58 tok/s`** on TarkhOS v0.2 for `MiniCPM5`) remain strictly opt-in.
- **Beginner Onboarding, 16-Language Help/FAQ, Markdown UI Fixes & Google Play Readiness**: Added a 3-step Beginner Onboarding Wizard and searchable `?` Help & FAQ across **all 16 locales** on Mobile & Desktop (plus 6-language `[H]` Help/FAQ, terminal QR pairing, and browser setup wizard on TarkhOS v0.2), fixed Markdown ordered lists (`1, 2, 3, 4` instead of `1, 1, 1, 1`) and strict `LTR` code blocks in Arabic RTL chats, added dedicated Android `play` vs `github` product flavors with full **16 KiB ELF page alignment (`0x4000`)**, and published our [Privacy Policy](docs/PRIVACY-POLICY.md).

### Verified Tarkh v2.4.3 Multi-Context Benchmarks (`temp=0.0`, Exact `v2.4.3` Final Binaries, `3/3` Needle Recall)

| Platform & OS | Champion (`0%` pruned `.tarkh`) | `0.5K` (`pp \| tg` · KV RAM) | `4.6K` 3-Needle (`pp \| tg` · Recall) | `16K` / `32K` (`pp \| tg` · SSD writes) | `64K` / `128K` / `256K` (`pp \| tg` · SSD writes) |
|---|---|---|---|---|---|
| **Galaxy S24 Ultra** (`12 GB`, `batt <= 34.5 C`) | **`Qwen4-35B-A3B`** (`7.96 GiB` `v2.1-M`) | **`92.64 \| 26.44`** (`pk 56.14` · **`50.6 MiB`, `-28.3%`**) | `76.86 \| 13.90` (**`3/3`**, SHA exact) | `32K`: **`73.85 \| 32.59`** (`pk 44.11`, lean `60.6M` hot) | `64K`: **`77.61 \| 29.74`** · `128K`: **`67.17 \| 26.92`** (`pk 37.60`) · **`256K`: `59.59 \| 18.43`** (`pk 28.46`, SHA exact) |
| **Galaxy S24 Ultra** (`12 GB`, `batt <= 34.5 C`) | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`) | **`177.81 \| 76.56`** (`+9.4%` vs `v2.4.1`; `CoPrune-12`: **`81.76`, `pk 92.57`** · `71.8 MiB`) | **`148.91 \| 23.73`** (`pk 45.11` · **`3/3`**, SHA exact) | **`132.87 \| 30.91`** / **`110.02 \| 34.55`** (`pk 47.12`, lean `112.9M`) | `64K`: `64.12 \| 9.19` (`pk 19.76`, `hit 100%`) |
| **Galaxy S24 Ultra** (`12 GB`, `batt <= 34.5 C`) | **`Inkling-2-Mini`** (`6.63 GiB`, Exact 3-pass) | **`48.17 \| 23.09`** (`pk 39.97`, **`+51.3%`** vs `v2.4.1`) | **`42.36 \| 6.79`** (**`3/3` exact**) | **`39.36 \| 19.51`** (`pk 26.30`) / **`41.84 \| 16.27`** (`pk 22.95`) | Lean `96.9 MiB` hot pool (`hit 100%`, `pread 0.00M`) |
| **Raspberry Pi 5** (`16 GB`, [**TarkhOS v0.2**](https://github.com/RubenTorney/tarkhos) `Smart OC v2`) | **`Qwen4-35B-A3B`** (`7.96 GiB` `v2.1-M`) | **`38.72 \| 28.58`** (cold **`40.76 \| 31.92`**, `pk 34.36` · **`50.6 MiB`**) | **`34.12 \| 12.93`** (**`3/3`**, SHA exact) | **`34.91 \| 25.57`** / **`33.76 \| 24.90`** (**`0.0 MiB` SSD**) | `64K`: **`30.56 \| 23.30`** (**`0.0 MiB` SSD** vs `560.8M` `v2.4.1`!) · `128K`: **`32.85 \| 22.01`** (`-51%` SSD) · **`256K`: `29.82 \| 18.86`** (`JSON 10.49`, **`+30.6%`** vs Stock) |
| **Raspberry Pi 5** (`16 GB`, **TarkhOS v0.2** `Smart OC v2`) | **`MiniCPM5-15B`** (`3.66 GiB`) / **`Inkling-2`** (`5.79 GiB`) | **MC5**: **`58.87 \| 28.72`** (`CoPrune-12`: **`31.74`**, `71.8M`) · **IK2**: **`26.20 \| 11.81`** (`+8.5% pp`) | **MC5**: **`46.28 \| 9.47`** (**`3/3`**) · **IK2**: `18.54 \| 4.91` (**`3/3`**) | **MC5**: **`44.14 \| 13.18`** / **`39.75 \| 12.54`** (**`0.0 MiB` SSD**) · **IK2 `16K`**: **`19.96 \| 9.60`** (**`0.0 MiB` SSD**) | **MC5 `64K`**: **`36.94 \| 10.55`** (`-51%` SSD) · **IK2 `32K`**: **`19.96 \| 9.23`** (`-85.8%` SSD, `0M` swap) |
| **Raspberry Pi 5** (`16 GB`, Stock RPi OS `2.40 GHz`) | **`Qwen4-35B`** / **`MiniCPM5-15B`** / **`Inkling-2`** | **Q4**: **`32.32 \| 26.86`** (`+6.8%` vs `v2.4.1`, JSON `13.70`) · **MC5**: **`52.78 \| 27.29`** (`CoPrune-12`: `30.83`) · **IK2**: `23.73 \| 9.17` | **Q4**: `31.30 \| 12.85` (`3/3`) · **MC5**: `42.77 \| 9.47` (`3/3`) · **IK2**: `18.61 \| 4.99` (`3/3`) | **Q4 `16K/32K`**: **`32.47 \| 24.91`** / **`28.02 \| 24.38`** (**`0.0M` SSD**) · **MC5**: **`41.57 \| 12.56`** / **`35.69 \| 11.96`** (**`0.0M` SSD**) · **IK2 `16K`**: `19.37 \| 9.49` (**`0.0M` SSD**) | **Q4 `64K`**: **`31.69 \| 23.05`** (**`0.0M` SSD**) · **Q4 `128K/256K`**: **`29.21 \| 21.30`** / **`24.46 \| 18.07`** (`maj=0`) · **MC5 `64K`**: `35.42 \| 10.10` |

---

## What's New in Tarkh v2.4.2 (Reliability Patch: MiniCPM5 FP16+BinKV Fix, OpenAI `stop` Sequences & Universal Prefill Cancel)

Real-condition HTTP/SSE/CLI QA across all 3 flagship MoE engines on Raspberry Pi 5 16 GB fixed 4 engine bugs (PR `#51`, `19/19 PASS`):

- **MiniCPM5-15B FP16 KV + BinKV Long-Context Fix (`minicpm5.hpp`)**: Removes a duplicate `finalize_attn_head_gate()` call in the FP16 GQA-4 BinKV path that corrupted outputs past `544` tokens on 16+ GB Linux, Raspberry Pi 5, macOS, and Desktop defaults (`kv=fp16 + BinKV-Q4(256)`). Verified exact needle recall on Raspberry Pi 5 at `1.3K`, `3.3K`, and `9.7K` (`227x` Turn-2 KV hit `262.1s -> 1.15s`) plus new `test_minicpm5_tarkh` Gate 11 (`cos=0.999865`, exact argmax).
- **Full OpenAI `"stop"` Sequence Support (`http_server.hpp`)**: Adds stream-safe `StopSequenceMatcher` (string or array of up to 16 stop strings, 0-byte holdback for 1-byte stops, UTF-8 boundary-safe holdback for multi-byte stops, clean EOF flush, exact `finish_reason: "stop"`) across `/v1/chat/completions` (SSE + non-streaming, normal + speculative decode) and `/completion`.
- **Layer-Level Prefill Cancel on `Qwen4` & `Inkling-2` (`qwen4exp.hpp`, `inkling2.hpp`, `http_server.hpp`)**: Ports layer-boundary TCP FIN cancellation with clean DeltaNet / ShortConv-SWA state reset to `Qwen4ExpEngine` and `Inkling2Engine`. Cuts Qwen4 mid-prefill cancel recovery on Pi 5 from **`12.79s -> 0.90-1.44s`** (`9x-14x` faster) and `Inkling-2` to **`2.36s`**, with verified intact multi-turn state afterward.
- **Explicit `--kv-sparse-k 0` CLI Override (`main.cpp`)**: Passing `--kv-sparse-k 0` at `--ctx >= 16384` now stays dense (`kv_sparse=dense(0)`) instead of being overridden by auto-BinKV.

---

## What’s New in Tarkh v2.4.1 (Community Release: Lossless `T>0` SpecInfer-Tree, Android Scheduler Boost, DSH 20K Cancel/KV & In-App Logs)

Huge thank you to our community contributors and testers who shaped this release: **[@dpthinker-ai](https://github.com/dpthinker-ai)** (PR `#46` & PR `#47`), **[@hiandy168](https://github.com/hiandy168)** (Issue `#36`), and **[@gomszab](https://github.com/gomszab)** (Issue `#14`)!

- **Lossless `T>0` SpecInfer-Tree, 11x NEON Sampler & Android Scheduler Overhaul (PR `#47`, thanks `@dpthinker-ai`)**:
  - Live `scaling_max_freq` Android core pinning, SELinux-proof `sched_getcpu()` live `core_ctl` pause detector (eliminating 8-on-6 spin-barrier preemption convoys on Qualcomm SoCs), throttled `sched_yield()` (`stime 45.8% -> 9.9%`), ADPF `1 ms` target, 16-wide NEON `build_target_dist()` (`11x` faster logit scan), and mathematically lossless `T>0` multi-branch **SpecInfer-Tree** verification.
  - Verified on real **Galaxy S24 Ultra** (`Qwen4-35B-A3B` + `Prexon v9`, `T=0.6`, 6T): **`19.15 -> 24.07 tok/s` (`+25.7%`, peak `36.38 tok/s`, `+9.8 pts` acceptance)**, and `+22.8%` `mean_len` / `+8.3%` warm decode on Snapdragon 8 Elite (`SM8750`).
- **Android `Auto(0)` Decode Threads & Opt-In Vulkan GPU Decode Toggle (PR `#46`, thanks `@dpthinker-ai`)**: Restores true `Auto (0)` decode thread selection and adds an Expert Mode switch for experimental `--vk-decode` with automatic CPU fallback.
- **Long-Context DSH / `pi-ai` Prefill Cancellation, Dead-Retry Eviction & Sink-Preserving DSpark KV Ring (PR `#48`, thanks `@hiandy168`)**:
  - **Layer-level MiniCPM5 prefill abort**: cuts post-disconnect recovery on `"Hello"` from `1.755s -> 0.031s` first byte (`56.6x` faster) on Galaxy S24 Ultra and `7.87s -> 0.02-0.17s` (`6.7x-10x` faster) on Raspberry Pi 5.
  - **Queued dead-retry eviction (`<= 100ms`)**: evicts direct-TCP FIN retries cleanly behind active inference while preserving Bluetooth `FRAME_HALF_CLOSE`.
  - **MiniCPM5 persistent `system + tools` & partial-abort `.kvcache`**: restores `16.6K` DSH prefixes from disk in `~120ms` (`1.22s` TTFT even after interleaved `"Hello"` turns).
  - **Sink-preserving bounded DSpark KV ring (`16` permanent sinks + `1,024` recent = `5.1 MiB` fixed vs `160-640 MiB`)**: cuts DSpark draft latency by `3.0x` (`116 -> 38.5 ms/step`), skips `~95%` of 20K prefill inject overhead, and lifts long-context MiniCPM5 decode by **`+46.8%` on Pi 5** (`6.37 -> 9.35 tok/s`) and **`+25.8%` on S24 Ultra** (`17.49 -> 22.00 tok/s`, `-18 C` cooler CPU die; short-context `25.0 -> 34.6 tok/s`, `+38.5%`).
- **Android In-App Engine Logs (PR `#48`, `#36`)**: Passes `--log-progress` by default, expands the native log ring to `500` lines with automatic API-key redaction, adds **Settings -> Engine Logs** with 1-click **Copy Logs**, and attaches recent logs to **Report a Bug**.

---

## What’s New in Tarkh v2.4.0 (`Tarkh-Spec v4`, `DSpark-Q4`, `Prexon v9 + TarkhSel`, Fast Cool Eco & Strict OpenAI SSE / LAN)

- **New Record Drafters (`100%` Lossless Verify, Zero Re-Quantization)**:
  - **Qwen4-35B-A3B (`Prexon v9 + TarkhSel` Q4, `212.4 MiB`)**: Frozen-backbone `TARKH001` selector alignment sweeps `v2.5` **5/5 domains on Galaxy S24 Ultra (`+6.6%` sustained `tok/s`, `+10.0%` acceptance)** and **5/5 domains on Raspberry Pi 5 (`15.6-15.9 tok/s` mean, `+17.3%`, `23.0 tok/s` code-edit, `mean_len 5.50`)**.
  - **MiniCPM5-15B-A2.5B (`DSpark-Q4 Hot-16K`, `DSPK0001`, `262 MiB`)**: Pre-packed Q4 binary (`3.14x` smaller than GGUF) with automatic `SpecGuard` zero-regression safety sweeps `EAGLE-3` across EN/code/math/JSON: **`41.2 tok/s` 4-EN mean (`49.8 tok/s` math, `106.9 tok/s` peak) on Galaxy S24 Ultra** and **`22.5 tok/s` EN code (`+99.6%` vs baseline, `+23.0%` vs EAGLE-3) on Raspberry Pi 5**, all `100%` bit-exact SHA-256.
  - **Inkling-2-Mini**: `Tarkh-Spec v4` Wave P0 (`MoE-CaDDTree`, SMMLA cost model, `SAM B<=24`) lifts Raspberry Pi 5 math decode by **`+16.1%` (`6.66 -> 7.73 tok/s`)** and adds opt-in `8.3 MiB` `LoopSpec-v2` self-speculation (`--selfspec-lora`).
- **Fast Cool Eco Mode (`4T` A720 on 8-Core Mobile SoCs)**: Pins Eco mode to big non-prime cores without heavy sleep throttling, delivering **`30.8-35.2 tok/s` on MiniCPM5** and **`28.0-31.0 tok/s` on Qwen4** at **`+0.0 C` xo-therm delta** on Galaxy S24 Ultra.
- **Strict DSH / `pi-ai` OpenAI SSE & Tool-Calling + PC/Pi LAN Mode (PR `#40`, `#36`)**: Unified `chatcmpl-*` stream IDs, opening `delta.role`, `stream_options.include_usage`, live streaming `tool_calls`, and optional `--lan` Bearer-token API gateway across Mobile, Desktop, and Raspberry Pi 5.
- **Community Polish (PR `#44`, `#14`, `#41`)**: `--bench-report` waits cleanly for background expert preloading (zero cold page-fault skew), Inkling-2 CLI `<|im_end|>` stop-token fix, Tarkh Desktop log buffer expanded `120 -> 1000` lines, and dynamic version strings in GitHub bug report titles.

---

## What’s New in Tarkh v2.2.1 (All-MoE Speed Boost, MiniCPM5 Hybrid Adreno 750, Document Studio, In-App Browser & Laptop Guard)

- **MiniCPM5-15B-A2.5B Spotlight (`3.75×` FR Chat, `163.0 t/s` Hybrid Prefill, `93.6 t/s` Peak on Galaxy S24 Ultra, `131K` Context)**: Automatic `MFlashKV-Edge` activation, `Tree-4 k=3` speculative tuning, `i8mm` hoisted `B<=512` prefill packing, and zero-opt-in **Hybrid Adreno 750 Vulkan prefill** (including gated `f_wq` N=8192 and parallel shared experts) transform `MiniCPM5-15B-A2.5B` into a pocket rocket at `131K` context: **`34.7 t/s` sustained (`93.6 t/s` peak) on FR Chat** (`9.3 → 34.7 t/s`), **`39.3 t/s` sustained (`83.9 t/s` peak) on EN Code**, **`38.5 t/s` (`97×` fewer page faults) on Code Edit**, **`163.0 t/s` on `1.56K` prefill**, and **`154.8 t/s` sustained on `4.65K` prefill** (`0` major page faults, `0-ULP` bit-exact vs CPU). **`Inkling-2-Mini`** also jumps to **`21.1 t/s` EN Code** and **`16.7 t/s` FR Chat (`+39%`)** with `0` page faults.
- **Native Document Studio (Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx` 16:9, PDF, Markdown, CSV)**: Live preview and 1-tap binary OOXML export right inside **Tarkh Mobile**, **Tarkh Desktop**, and the **Embedded Phone Web PWA** (zero cloud, zero external dependencies).
- **Clickable Citations & Swiss-Monochrome In-App Web Browser**: Every Web Search and Deep Research answer renders clickable inline `[1]` pills and a source bar that opens pages directly inside Tarkh's built-in reader modal without leaving the app.
- **Strict 16-Language Lock & Continuous Manual-Stop Voice Dictation**: Responses stay locked to your selected UI language (even when citing English web sources) across all 16 locales on Mobile, Desktop, and Web PWA; Android voice dictation now records continuously across natural pauses until you tap Stop.
- **Zero-Root Laptop Thermal & Frequency Guard (`Eco / Balanced / Max`)**: Automatic laptop detection in `quanta_core` and `tarkh_desktop` with RAII frequency/EPP throttling (`intel_pstate`, `cpufreq`, DBus `powerprofilesctl`) and dynamic thread-knee shedding to keep thin-and-light laptops cool and quiet under sustained local inference.

<table>
  <tr>
    <td align="center" width="25%">
      <img src="docs/assets/screenshots/mobile-v221-sources-fr.png" width="100%" alt="Tarkh v2.2.1 Live MiniCPM5 Web Sources on S24 Ultra" /><br/>
      <sub><b>MiniCPM5 + Clickable Sources</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/assets/screenshots/mobile-v221-inapp-browser.png" width="100%" alt="Tarkh v2.2.1 In-App Web Browser on S24 Ultra" /><br/>
      <sub><b>In-App Web Browser</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/assets/screenshots/mobile-v221-studio-excel.png" width="100%" alt="Tarkh v2.2.1 Document Studio Excel Preview on S24 Ultra" /><br/>
      <sub><b>Document Studio (.xlsx)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/assets/screenshots/mobile-v221-studio-pptx.png" width="100%" alt="Tarkh v2.2.1 Document Studio 16:9 PPTX Deck on S24 Ultra" /><br/>
      <sub><b>Document Studio (.pptx 16:9)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="docs/assets/screenshots/desktop-v221-studio-pptx.png" width="100%" alt="Tarkh Desktop v2.2.1 Document Studio 16:9 PPTX" /><br/>
      <sub><b>Tarkh Desktop Document Studio (.docx / .xlsx / .pptx)</b></sub>
    </td>
    <td align="center" colspan="2">
      <img src="docs/assets/screenshots/desktop-v221-laptop-guard.png" width="100%" alt="Tarkh Desktop v2.2.1 Laptop Thermal & Frequency Guard Cockpit" /><br/>
      <sub><b>Tarkh Desktop Zero-Root Laptop Thermal Guard</b></sub>
    </td>
  </tr>
</table>

---

## What’s New in Tarkh v2.2 (`Tarkh-Spec v3.2`, `MFlashKV-Edge v3` & `DFlash-2 v2.5`)

- **Automatic Cross-Model Speedup (Zero Re-Quantization)**: New single-pass **`L1-Deq 4×4 SDOT` / `4×8 SMMLA`** & pure-NEON **Radix-4 FWHT** TVQ kernels accelerate every existing `.tarkh` model (`Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini`) out of the box with `0-ULP` bit-exact parity.
- **`Tarkh-Spec v3.2` + On-Policy `DFlash-2 v2.5` Drafter (`212 MiB`)**: Dynamic Context-1K OOV vocab, Oracle `Hazard-K*`, full `k=7` & adaptive `MS-16 {7, 11, 15}` scaling, and Edit-Aware `SAM` win **`12/12` context tiers (`0.5K → 256K`)** with zero quality loss, reaching **`48.8 t/s` sustained (`63.9 t/s` peak, `+20.6%` avg, up to `+50.6%` @ `32K`)** on **Galaxy S24 Ultra** and **`25.0 t/s` sustained (`28.5 t/s` peak, `+14.3%` Code-Edit / `+20.0%` JSON, up to `+55.6%` @ `32K`)** on **Raspberry Pi 5**.
- **`MFlashKV-Edge v3` & `40×` Desktop Vulkan Prefill**: Bounded-RAM pre-RoPE `K_pre` + `AsymKV` gist pool + `< 0.5 ms` CountSketch flash rehydration (`171 MiB` KV at `128K`, `261 MiB` at `256K`), plus chunked `B=8` GPU Vulkan prefill (`12,034 ms → 163 ms`, `30–50×` faster on RTX 3090) and `TARKH_VK_GPU_INDEX` multi-GPU selection.

<p align="center">
  <img src="reports/v2/tarkh_v22_whats_new.svg" width="100%" alt="What's New in Tarkh v2.2, 4 Automatic Lossless Breakthroughs" /><br/>
  <img src="reports/v2/tarkh_v22_real_silicon_gains.svg" width="100%" alt="Tarkh v2.2 Real Silicon Speedups on Galaxy S24 Ultra and Raspberry Pi 5 (0.5K to 256K)" />
</p>

---

## Previous Release Highlights (Tarkh v2.1)

- **`~2×` Mobile Multi-Context Speedup (`Qwen4-35B-A3B` on Galaxy S24 Ultra, Zero Quality Loss) & `+62%` on Raspberry Pi 5**: Unified `quanta_core v2.1` runtime (`spec_k=5` 6-slot `i8mm SMMLA` alignment, FP16 register-fused DeltaNet state, hot-expert `madvise` skip, demand-aware Phase-2 preload, exact `0-ULP` full-vocab verify, and built-in `0 MiB` Suffix Automaton `SAM` drafter) pushes **`Qwen4-35B-A3B`** on a 12 GB Galaxy S24 Ultra from **`22.0 → 39.6–50.2 t/s` @ `0.5K`**, **`19.5 → 34.1 t/s` @ `16K`**, **`19.6 → 29.3 t/s` @ `32K`**, **`17.4 → 34.5 t/s` @ `64K` (`1.98×`)**, **`17.0 → 30.0 t/s` @ `128K`**, and **`11.2 → 20.8 t/s` @ `256K` (`+85%`, `260.9 MiB` KV)**, and on **Raspberry Pi 5 16 GB (Cortex-A76)** boosts **`Qwen4-35B`** from **`7.8 → 12.7–13.0 t/s` (`+62%`)**, **`MiniCPM5-15B`** to **`12.4–14.4 t/s`**, and **`Inkling-2-Mini`** from **`5.2 → 5.6–7.3 t/s`** (`0-ULP` verified)!
- **Zero-Opt-In Vulkan 1.2 GPU Decode & Runtime CPUID x86 Acceleration**: Automatic hardware capability probe + live `<1 ms` `0-ULP` Vulkan 1.2 GPU canary (`122` validated SPIR-V shaders covering `TVQ1.5_2D`, `TVQ2..TVQ4`, and `4D-VQ`, plus GPU-resident `DFlash-2` on capable desktop/workstation GPUs) with automatic silent fallback; portable x86-64 binaries gain runtime CPUID `AVX-VNNI` & `AVX-512-VNNI` dispatch, physical-core SMT deduplication, platform-aware thermal thresholds, 1-click **Auto-Tune**, native auto-drafter discovery, and a 1-line Linux installer (`bin/install-linux.sh`).
- **Tarkh v2.1 Multi-Tier Models (All Live Now on Hugging Face)**: Every Edge MoE champion now ships complete **`S / M-Compact / M / L / XL`** `TARKH001` tiers (`0%` expert pruning, exact full vocab) inside [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2), [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2), and [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) : spanning **`3.66 GiB`** (`6–8 GB` phones) up to **`14.84 GiB`** (**`99.2%` of BF16** on `Qwen4-35B v2.1-XL`, **`98.8%` of BF16** on `Inkling-2 v2.1-L`, **`96.8%` of BF16** on `MiniCPM5 v2.1-L`, and **`16/16 (100%)`** live tool-calling across all `Qwen4` `v2.1` tiers!).
- **Downloadable iPhone / iPad `.ipa` & macOS Apple Silicon Binaries on GitHub Releases**: Every GitHub Release automatically ships **`Tarkh-iOS-arm64-unsigned.ipa`** (2-minute sideload via AltStore / SideStore / Sideloadly with a free Apple ID), **`Tarkh-macOS-arm64.app.zip`**, **`quanta_core-macos-arm64`**, and **`tarkh-desktop-macos-arm64`** alongside Android ARM64 APK and Linux binaries!

<p align="center">
  <img src="reports/v2/tarkh_v21_s24u_qwen4_multicontext_gain.svg" width="100%" alt="Tarkh v2.0 vs v2.1 Galaxy S24 Ultra Qwen4-35B Multi-Context Speedup (0.5K to 256K)" />
</p>

### Tarkh v2.1: Complete Verified Multi-Tier Quality Matrix (`S / M / L / XL`, All Live on HF)

| Model Family & Tier (`0%` pruned, exact full vocab) | Active Size | Target RAM | 4-Bench Avg | % of BF16 | GSM8K (`200`) | HumanEval (`164`) | Teacher-Forced `WT2 PPL` | **16-Task Tool-Call** |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-Tarkh-v2.1-M`** *(M-Compact, 1-reg NEON)* | **`7.96 GiB*`** | **8–12 GB** | `70.31%` | `94.8%` | `72.50%` | **`61.59%`** | **`7.435`** | **`16/16 (100.0%)`** |
| `Qwen4-35B-Tarkh-v2.0` *(Tier M baseline)* | `8.79 GiB*` | 12 GB | `71.72%` | `96.7%` | `73.00%` | `50.61%` | `8.111` | `15/16 (93.8%)` |
| **`Qwen4-35B-Tarkh-v2.1-L`** *(TVQ3 + TVQ2.5)* | **`11.33 GiB*`** | **16 GB** | **`72.67%`** | **`98.0%`** | **`83.00%`** | **`72.56%`** | **`7.833`** | **`16/16 (100.0%)`** |
| **`Qwen4-35B-Tarkh-v2.1-XL`** *(TVQ4 + TVQ3)* | **`14.84 GiB*`** | **24–32 GB** | **`73.60%`** | **`99.2%`** | **`85.50%`** | **`81.71%`** | **`7.486`** | **`16/16 (100.0%)`** |
| **`Inkling-2-Tarkh-v2.1-S`** *(1-reg NEON, beats v2.0)* | **`5.79 GiB`** | **8–12 GB** | **`69.72%`** | `93.0%` | *queued* | *queued* | **`8.105`** | *queued* |
| **`Inkling-2-Tarkh-v2.1-L`** *(beats `UD-IQ2_XXS` +1.0 pp)* | **`9.36 GiB`** | **16 GB** | **`74.02%`** | **`98.8%`** | *queued* | *queued* | **`7.405`** | *queued* |
| **`MiniCPM5-15B-Tarkh-v2.1-S`** *(1-reg NEON, iPhone/Pi 5)* | **`3.66 GiB`** | **6–8 GB** | `62.69%` | `91.1%` | *queued* | *queued* | **`11.335`** | *queued* |
| **`MiniCPM5-15B-Tarkh-v2.1-L`** *(beats `IQ2_M` +0.7 pp)* | **`5.65 GiB`** | **8–16 GB** | **`66.60%`** | **`96.8%`** | *queued* | *queued* | **`10.263`** | *queued* |

> *Full 22-checkpoint tables (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `± SE`, BF16 / Unsloth / Bartowski references, exact SHA-256 fingerprints, and upgraded Pareto/quality charts) in [docs/QUALITY-PAPER-v2.md](docs/QUALITY-PAPER-v2.md).*

---

## Core Foundation (Tarkh v2.0+)

- **Self-Contained `.tarkh` (`TARKH001`, `TVQ + PV-Tuning`) Native Format**: Single-file bundles embedding hardware-prepacked vector-quantized weights (`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`), `INT8` embeddings, `BF16/FP32` exact norms & routers, tokenizer, and model config. Native `NEON / SDOT / i8mm` (ARM64), **Adreno 750 Vulkan 1.1 DP4A Hybrid Prefill** (RAM-aware auto CPU/GPU switch), and `AVX2` (x86-64) kernels verified to `0-ULP` parity. All four champions ship with **0% expert pruning** and **100% exact full-vocabulary logits**. See [docs/TARKH-FORMAT.md](docs/TARKH-FORMAT.md).
- **Automatic `TARKH-MFlashKV-Edge v2` (`Block-16 BinKV-Q4` + `4 KiB`-Aligned Native `f2fs` / `APFS` Unlinked Spill) : Zero Opt-In up to `256K`**: Enabled **100% automatically** across all 4 champions and Android, iOS, Raspberry Pi 5, and Tarkh Desktop, proven **`0-ULP` (`0.000000e+00`) bit-exact** across fresh `MFlashKV`, `.kvcache` save/restore interop, truncate/partial restore, and `128K`, with **Vault-7 `6,146`-token Needle-in-a-Haystack** (`67%` spilled to disk) recalling exact `AMBER-FALCON-9421` at **`95.6×` lower read amplification** (`1,559.23 → 16.30 MiB`). Cuts `128K–256K` KV RAM by **`-84.1%` to `-90.3%`**, unlocking the **first-ever `256K` 35B MoE on a 12 GB phone** (`Qwen4-35B`: `pp 49.9 / tg 11.2 t/s`, `260.9 MiB` vs `2,260 MiB`, **`-2.0 GiB` RAM**), `128K` `Qwen4-35B` at **`pp 59.9 / tg 17.0 t/s`** (`170.5 MiB`) and **`7.96 t/s` JSON** (`70.6 MiB`, `0` swap) on **Raspberry Pi 5 16 GB**, and `128K` `Nanbeige4.3-3B` at **`-8.84 GiB` RAM** (`978.1 vs 10,032 MiB`)! Paired with **Lazy Geometric KV**, persistent `.kvcache` (`159 ms` S24 Ultra, `34.9 ms` Pi 5), and **Auto-Compact (`80%` + `/compact`)**.
- **Automatic Quanta Hot-Expert RAM Pool & Qwen4 v2.0 Runtime Boost (Zero-Opt-In, Zero Quality Loss)**: On memory-constrained devices (`8–12 GB` Android/iPhone, `8 GB` Raspberry Pi 5), `quanta_core` automatically pins hot MoE experts in anonymous RAM (`RssAnon`) while streaming cold experts through a zero-pollution `::pread()` cold bypass (`POSIX_FADV_DONTNEED` on Linux/Android, `F_NOCACHE` + `os_proc_available_memory()` strict Jetsam safety floor on iOS). Paired with our **20/80 work-stealing `ThreadPool`**, **native `.tarkh` PLE RAM cache with parallel `QD=6` `::pread()`**, and **EMNLP 2026 *"Watch Your Norms"* (Eq. 4) `token_alpha` router scaling** (`GSM8K-50 = 94.0%`, `26/26` `100%` `TC16 + Math10` at `K=6`). On `>=16 GB` devices, models stay 100% full-RAM resident with zero overhead. **No CLI flags required.**
- **1-Click Turnkey Gallery Bundles + Lazy Vision (`0 ms` / `0 MiB` Boot)**: Install complete ready-to-run bundles in a single tap from **Tarkh Mobile** or **Tarkh Desktop / USB-C Remote Bridge**, **`Qwen4-35B-A3B`'s 1-Click Turnkey Bundle** includes Base (`8.79 GiB`) + `pread` PLE (`5.07 GiB`) + `DFLASH-2` ML-24K (`0.14 GiB`) + **Lazy Vision `mmproj` (`0.57 GiB`, 27-layer ViT)** with **`0 ms` boot penalty and `0 MiB` RAM idle** until your first image is attached! All 4 bundles include their aligned lossless drafters (`DFLASH-2` / `EAGLE-3`) plus automatic **Lossless Prompt-Lookup** (`+38.0%` S24 Ultra, `+87.5%` Pi 5, `100%` bit-exact).
- **Web Search & Deep Research Harness V2 (Zero API Key, SSRF-Hardened)**: Federated multi-provider search (`8` sources Quick / `12–16` sources Deep Research) featuring **entity-preserving query cleaning**, **strict topic-gated developer/research sources** (GitHub, Hacker News, arXiv queried only when relevant), **query-focused Readability full-page excerpt reranking**, and **native Deep Research completion notifications** on both Android and Tarkh Desktop.
- **Tarkh Desktop (`1.7 MiB` Pure Rust) & Mobile Overhaul (16 Languages)**: Pure-Rust zero-crate desktop client for **Linux, macOS, Windows & Raspberry Pi 5 (8 GB & 16 GB)** with **1-Tap USB-C Pairing**, **clean Desktop teardown** (zero orphan processes), **`256K` remote context support**, live diagnostic cockpit, Android **`ForegroundService`** resumable downloader, native iOS `QuantaCore.xcframework` Beta, clean **`Eco / Balanced / Max`** power profiles, and **opt-in Community Hardware Benchmarks (`hardware-bench.yml`)**. *(Interactive **Tarkh CLI**, **To Be Announced (TBA)**.)*

---

## Live Screenshots Gallery (v2.4.3: 16-Language Mobile & Desktop)

<table>
  <tr>
    <td align="center" width="25%">
      <img src="docs/assets/screenshots/mobile-en-live.png" width="100%" alt="Tarkh v2.4.3 Android Live Workspace (English)" /><br/>
      <sub><b>Mobile Live (English · v2.4.3)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.4.3 Android Live Workspace (Français)" /><br/>
      <sub><b>Mobile Live (Français · v2.4.3)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/assets/screenshots/mobile-ja-live.png" width="100%" alt="Tarkh v2.4.3 Android Live Workspace (日本語)" /><br/>
      <sub><b>Mobile Live (日本語 · v2.4.3)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/assets/screenshots/mobile-ar-live.png" width="100%" alt="Tarkh v2.4.3 Android Live Workspace (العربية RTL)" /><br/>
      <sub><b>Mobile Live (العربية RTL · LTR Code)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="4">
      <img src="docs/assets/screenshots/desktop-live.png" width="92%" alt="Tarkh Desktop v2.4.3 Live Workspace & Diagnostic Cockpit" /><br/>
      <sub><b>Tarkh Desktop v2.4.3 (Pure Rust · 1.7 MiB · Linux / macOS / Windows / Pi 5)</b> · <i>All 16 locales captured in <code>docs/assets/screenshots/</code> (Mobile + Desktop) · <a href="docs/USB-COMPUTE-SERVER.md">Step-by-step Pi, QR &amp; OpenCode guide</a> · <a href="https://github.com/RubenTorney/tarkhos">TarkhOS v0.2 Pi 5 Bare-Metal OS</a></i></sub>
    </td>
  </tr>
</table>

---

## 1. Four Frozen Tarkh v2.0 Champion Models

All four champions use **0% expert pruning**, **100% exact full-vocabulary logits** (no lossy vocab truncation), and unified **`TARKH001` (`TVQ + PV-Tuning`)** weights:

| Flagship Model | Architecture | 1-Click Turnkey Bundle | Effective bpw | Companion Drafter | Teacher-Forced 6-Domain Drift vs BF16 | **Live Tool-Calling (16-Task)** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE (`256E`, 0% pruned) | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K (`0.14 GiB`) | `KL 0.2769` · `Top-1 82.3%` (1-step) · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *(matches `UD-IQ2_XXS` 21.79 GiB)* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 3-Loop 48L (Exact `K=8`) | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K (`0.21 GiB`) | `KL 0.1353` · `Top-1 88.1%` (1-step) · `0% JSON flip` | **`14/16 (87.5%)`** *(vs `UD-IQ2_XXS` 7.90 GiB: 12/16)* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE (`160E`, top-16, 0% pruned) | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5 (`0.03 GiB`) | `KL 0.2300` · `Top-1 83.7%` (1-step) · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *(matches `IQ2_M` 5.41 GiB; `92.3%` JSON, `100%` abst.)* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 2-Loop 44L Dense | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K (`0.26 GiB`) | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *(vs `BF16` & `Q4_K_M`: 15/16)* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **Why Tarkh v2.0 ships the full-TVQ `8.79 GiB` `Qwen4-35B-A3B` build (and no lossy 1-bit `S` variant):** In our quality audit, a 1-bit cold-expert `Qwen4-S` (`7.52 GiB`) experiment dropped `GSM8K` from `73.0%` down to `10.0%` and was quarantined from v2.0. Rather than compromising quality, Tarkh v2.0 ships the single uncompromised **`8.79 GiB` `TVQ2 + PV-Tuning`** Qwen4 build paired with our automatic **Quanta Hot-Expert RAM Pool** (`0%` quality loss) for 12 GB phones and 8–16 GB Pi 5, while recommending **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** for 8 GB phones. A quality-gated compact `S` variant (`>=1.5 bpw` `TVQ1.5`, protecting code & math experts) is targeted for v2.1; see [docs/TARKH-FORMAT.md](docs/TARKH-FORMAT.md).

### Exact Per-Role Mixed-Precision Quantization Anatomy

Because every tensor role has different sensitivity, Tarkh v2.0 allocates precision explicitly by role, disclosed in full directly from each file’s `TARKH001` header:

<p align="center">
  <img src="reports/v2/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Tarkh v2.0 Exact Per-Role Mixed-Precision Quantization Anatomy" />
</p>

---

## 2. Multi-Benchmark Quality, Pareto Frontier & Tool-Calling vs Trusted Reference Targets

> **Evaluation philosophy:** Our goal is **not** to "beat" Unsloth, Bartowski, or llama.cpp. We use full-precision **BF16 / Q8_0** checkpoints and well-established community GGUFs (**Unsloth Dynamic `UD-Q4_K_M` / `UD-IQ2_XXS`**, **Bartowski `IQ2_M`**, official **`Q4_K_M` / `Q3_K_M`**) as **trusted quality reference targets** on the exact same frozen deterministic pack (`seed=42`, `sha256=e5a5ec12...`) : giving everyone an honest, verifiable yardstick of how much fidelity Tarkh v2.0 preserves inside smartphone and Raspberry Pi RAM envelopes. Full multi-benchmark paper & exact `± SE` tables: **[docs/QUALITY-PAPER-v2.md](docs/QUALITY-PAPER-v2.md)** · Open reproduction harness: **[benchmarks/QUALITY-PROTOCOL.md](benchmarks/QUALITY-PROTOCOL.md)**.

<p align="center">
  <img src="reports/v2/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh v2.0 Mobile Pareto Frontier: 4-Benchmark Quality vs Active Footprint" />
</p>

<p align="center">
  <img src="reports/v2/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Tarkh v2.0 Multi-Benchmark Quality vs BF16 and Community GGUFs" />
</p>

### Master Quality Summary (`Frozen Pack seed=42`, `temp=0.0`, Exact Full Vocab)

Generative tasks (`GSM8K`, `HumanEval`, `16-Task Tool-Calling`) for Tarkh v2.0 were executed directly on the real C++20 **`quanta_core`** runtime reading the frozen `.tarkh` files:

| Model Family | Variant | Active Size | MMLU (`1,140`) | 4-Bench Avg | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **16-Task Tool-Call** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *(ceiling)* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | - |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(ref)* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(compact ref)* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(96.7% BF16)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *(ceiling)* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | - |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(ref)* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(compact ref)* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(92.8% BF16)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | Official `BF16` *(ceiling)* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | - |
| MiniCPM5-15B | Official `Q4_K_M` *(ref)* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(compact ref)* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(92.5% BF16)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | Official `BF16` *(ceiling)* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Official `Q4_K_M` *(ref)* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Community `Q3_K_M` *(compact ref)* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(86.0% BF16)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *Full `ARC-Challenge (1,172)`, `HellaSwag (1,000)`, `WinoGrande (1,267)`, `± SE` bounds, choice agreement, and methodological notes (`†` imatrix WikiText-2 sharpening, `‡` per-chunk BOS alignment) are published in [docs/QUALITY-PAPER-v2.md](docs/QUALITY-PAPER-v2.md) and [docs/EVALUATION-PROTOCOL.md](docs/EVALUATION-PROTOCOL.md).*

<p align="center">
  <img src="reports/v2/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.0 Live Multilingual Tool-Calling & Size vs Reference Baselines" />
</p>

<!-- KL_TABLE_START -->
### Teacher-Forced 1-Step Distributional Drift (`KL Divergence` vs `BF16` / `Q8_0` Reference Targets)

To isolate 1-step teacher-forced weight-compression drift transparently (separate from closed-loop generative rollouts above), we report teacher-forced **KL Divergence** (`KL(P_ref || P_quant)`) and **Top-1 logit agreement** on held-out text alongside established community GGUF baselines (teacher-forced `llama-perplexity --kl-divergence` on `wikitext-2-raw-v1` test):

| Model Family | Variant | Footprint | Reference Base | Teacher-Forced KL Divergence (`↓` lower is closer) | Teacher-Forced Top-1 Match | Closed-Loop 16-Task Tool-Calling |
|---|---|---:|---|---:|---:|---:|
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6-dom)* | **`0.2769`** *(ΔPPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(ref target)* | `32.77 GiB` | `Q8_0` *(WT2)* | `0.0476 ± 0.0032` | `91.6%` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(compact ref)* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6-dom)* | **`0.1353`** *(0% JSON HC-flip)* | **`88.1%`** | **`14/16 (87.5%)`** |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(ref target)* | `15.47 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0028 ± 0.0003` | `97.8%` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(compact ref)* | `7.90 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0921 ± 0.0030` | `87.1%` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6-dom)* | **`0.2300`** *(ΔPPL `+7.35%`, 1-step Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| MiniCPM5-15B | Official `Q4_K_M` *(ref target)* | `8.49 GiB` | `Q8_0` *(WT2)* | `0.0368 ± 0.0009` | `91.2%` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(compact ref)* | `5.41 GiB` | `Q8_0` *(WT2)* | `0.1799 ± 0.0052` | `81.8%` | `12/16 (75.0%)` |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6-dom)* | **`0.4373`** *(ΔPPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
| Nanbeige4.3-3B | Official `Q4_K_M` *(ref target)* | `2.60 GiB` | `BF16` *(WT2)* | `0.0749 ± 0.0060` | `89.0%` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Community `Q3_K_M` *(compact ref)* | `2.02 GiB` | `BF16` *(WT2)* | `0.3596 ± 0.0127` | `73.2%` | `14/16 (87.5%)` |

> *Note: `6-dom` teacher-forced 1-step KL is measured against full `BF16` across 6 held-out domains (prose, code, math, JSON, tools, multilingual) with runtime `INT8` activation simulation (`a8=True`). `WT2` teacher-forced KL is measured on `wikitext-2-raw-v1` test (`512`-token chunks, second-half scored tokens, matching `llama-perplexity --kl-divergence`). `*` Qwen4-35B resident weights are `8.79 GiB` + `5.07 GiB` zero-readahead `::pread()` PLE table.*
<!-- KL_TABLE_END -->

---

## 3. Reproducible Hardware Benchmarks (`Transparent Protocol v2.0` & Real-World Live Sessions)

Every benchmark below strictly separates prefill (`pp`) from decode (`tg`), never counts rejected draft tokens, discloses exact binary/model SHA256, RAM/swap, thermal readings, Plain `B=1` vs Lossless Speculative, and **unique non-repetitive multi-context scaling with a 3-field Needle-in-a-Haystack factual recall gate**.

<p align="center">
  <img src="reports/v2/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 Galaxy S24 Ultra and Raspberry Pi 5 Transparent Multi-Context Benchmarks" />
</p>

<!-- HW_TABLE_START -->
### A. Consolidated 4-Model Galaxy S24 Ultra (`12 GB`) Scaling: `TARKH-MFlashKV-Edge v2` (Zero Opt-In Auto)

Measured on a **fan-cooled Galaxy S24 Ultra (`12 GB`, 2× Active Fans, 4-Sensor Cold Gate `batt 27.0–31.4 °C`)** with **zero opt-in flags**: automatic `TARKH-MFlashKV-Edge v2` (`Block-16 BinKV-Q4` + `4 KiB`-aligned native `f2fs`/`APFS` unlinked spill), **`0-ULP` (`0.000000e+00`) bit-exact parity** proven across all 4 `.tarkh` models, and **Vault-7 `6,146`-token Needle-in-a-Haystack (`67%` spilled)** recalling exact `AMBER-FALCON-9421` with **`95.6×` lower read amplification** (`1,559.23 → 16.30 MiB`):

| Champion (`0%` pruned, 1-Click Bundle) | `0.5K` (`pp \| tg`) | `16K` (`pp \| tg`) | `64K` (`pp \| tg`) | `128K` (`pp \| tg` · KV RAM) | `256K` (`pp \| tg` · KV RAM) |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision, Adreno 750 Vulkan + `K=6+Eq.4`) | **`69.8 \| 22.0 t/s`** (`kv 6.1 MiB`, `0` spill) · `4K`: **`67.1 \| 20.1`** (`41.1 MiB`) | **`66.6 \| 19.5 t/s`** (`kv 91.8 MiB`, `-35%`) · `32K`: **`65.4 \| 19.6`** (`103.0 MiB`, `-64%`) | **`60.6 \| 17.4 t/s`** (`kv 125.5 MiB`, `-78%`, `2.0×`) | **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%` / `-960 MiB`**) | **`49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`**, 1st 256K 35B MoE on 12 GB phone!) |
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` + `EAGLE-3` Tree-5) | **`136.8 (peak) / 79.0 \| 41.5 (39.9) t/s`** (`kv 13.2 MiB`, `0` spill) | **`87.8 \| 49.3 t/s`** (`acc 89.0%`, `kv 130.9 MiB`) | **`63.5 \| 32.8 t/s`** (`acc 88.0%`, `kv 183.4 MiB`, `-77%`) | **`46.8 \| 11.7 t/s`** (`253.4 vs 1,597 MiB`, **`-84.1%` / `-1.31 GiB`**, `+13.9×` Block-16) | **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%` / `-2.73 GiB`**) |
| **`Inkling-2-Mini`** (`6.63 GiB` + `DFLASH-2` 16K, Exact `K=8`) | **`22.9 \| 23.1 t/s`** (`acc 68.8%`, `kv 56.3 MiB`, `0` spill) | **`36.0 \| 13.9 t/s`** (`kv 244.6 MiB`) | **`22.7 \| 14.9 t/s`** (`kv 304.6 MiB`, `-77%`) | **`31.9 \| 9.9 t/s`** (`384.6 vs 2,464 MiB`, **`-84.4%` / `-2.03 GiB`**) | - |
| **`Nanbeige4.3-3B`** (`1.65 GiB` + `DFLASH-2` 16K, Adreno 750 Vulkan) | **`72.3 \| 16.0 t/s`** (`kv 72.5 MiB`, `0` spill) | **`43.1 \| 7.1 t/s`** (`kv 208.1 MiB`) | **`27.8 \| 2.8 t/s`** (`kv 538.1 MiB`) | **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`**, previously impossible on 12 GB!) | - |

- **Galaxy S24 Ultra Live Domain Peaks (`Qwen4-35B`)**: **`28.4 t/s`** structured JSON / **`22.7 t/s`** Code; **`GSM8K-50 = 94.0%`** & **`26/26 (100% TC16 + Math10)`** with `K=6 + EMNLP 2026 Eq. 4`.
- **Raspberry Pi 5 (`16 GB`, `0.5K → 256K` `MFlashKV-Edge v2` Auto)**: **`Qwen4-35B-A3B`** holds **`7.8 → 7.4 t/s @ 128K → 6.3 t/s @ 256K`** (`pp 22.8 → 22.2 → 19.5`, `170.5–260.9 MiB` KV, `0` swap); **`MiniCPM5-15B`** hits **`13.1 → 13.3 @ 64K → 10.3 @ 128K → 6.0 t/s @ 256K`** (`pp 32.9 → 19.8 → 14.0`); **`Inkling-2-Mini`** holds **`5.2 → 3.8 t/s @ 128K`** (`pp 21.1 → 15.5`, `384.6 MiB` KV)!

### B. Raspberry Pi 5 (`16 GB` / `8 GB`), Plain `B=1` Baselines & Live Multi-Turn Sessions

| Champion (`0%` pruned, exact full vocab) | Device | Plain `B=1` Decode / Prefill (t/s) | Lossless Spec / Live Highlights | Verified Multi-Context + Needle `3/3` | Report |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`19.43`** · `pp 77.2` | **`28.4`** live JSON / **`22.7`** Code (`41.76` protocol peak) | **`256K` tok** @ **`11.2 t/s`** (`128K` @ **`17.0 t/s`**, `kv 170.5 MiB`) | [JSON/MD](benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Raspberry Pi 5** (`4T`) | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** Code / **`10.58`** live Desktop summary | **`256K` tok** @ **`6.3 t/s`** (`128K` @ **`7.4 t/s`**, `pp 22.2` flat, `0` swap) | [JSON/MD](benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K` (`acc 89%`) · **`31.20`** Turn 1 live app | **`256K` tok** @ **`8.2 t/s`** (`128K` @ `11.7`, `64K` @ **`32.8 t/s`**) | - |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Raspberry Pi 5** (`4T`) | **`12.04`** · **`pp 45.6`** | **`17.84`** sustained (`EAGLE-3`) · **`13.3`** @ `64K` | **`256K` tok** @ **`6.0 t/s`** (`128K` @ **`10.3 t/s`**, `kv 253.4 MiB`) | - |
| **Inkling-2-Mini** (`6.63 GiB`) | **Galaxy S24 Ultra** (`6T`) | **`14.62`** *(peak `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K` (`27.16` JSON peak, `acc 69%`) | **`128K` tok** @ **`9.8 t/s`** (`kv 384.6 MiB`, `-84.4%`) | [JSON/MD](benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini** (`6.63 GiB`) | **Raspberry Pi 5** (`4T`) | **`5.18`** · `pp 20.4` | **`5.76`** (`acc 72%`, `0 majflt`) | **`128K` tok** @ **`3.8 t/s`** (`pp 15.5`, `kv 384.6 MiB`) | - |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`9.95`** *(peak `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** Code (`16.0` @ `0.5K`) | **`128K` tok** @ **`1.5 t/s`** (`kv 978.1 MiB`, `-90.3%` / `-8.84 GiB`) | [JSON/MD](benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Raspberry Pi 5** (`4T`) | **`4.61`** · `pp 19.3` | **`6.21`** JSON (`0 majflt`) | **`2,468` tok** @ `2.46 t/s` (`3/3` Needle) | [JSON/MD](benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
<!-- HW_TABLE_END -->

> **EMNLP 2026 *"Watch Your Norms"* (Eq. 4 `token_alpha`) `K=6` Validation (`Qwen4-35B-A3B`):** Validated at **`94.0%` on `GSM8K-50`** and **`26/26 (100% TC16 + Math10)`** vs `25/26` naive, reducing UFS reads by `-27%` while sustaining **`pp 59.9 / tg 17.0 t/s` at `128K`** and **`pp 49.9 / tg 11.2 t/s` at `256K`** on **Galaxy S24 Ultra**, and **`24.00 t/s` Q1 `pp` (`+48%`) / `7.19 t/s` pure `B=1` / `7.96 t/s` `128K` JSON** on **Raspberry Pi 5 (`16 GB`)**.

### Reproduce on Your Own Device (1 Command)

```bash
# Raspberry Pi 5 / Linux ARM64 / x86-64
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384

# Android smartphone over USB-C (e.g. Galaxy S24 Ultra)
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384
```

### Opt-In Community Hardware Benchmarks & Automatic Device Profiles

Run `./quanta_core --model <model.tarkh> --bench-report` (or tap **Share my benchmark (GitHub)** in Tarkh Mobile / Desktop) to submit an anonymized JSON report (`tarkh-bench-report-v2`, exact device/SoC, thermal sensors, CPU frequency caps, battery level, KV/MFlashKV cache profile & timings; zero prompts, zero personal data) via [GitHub Benchmark Report Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml). Community telemetry feeds automatic per-device tuning profiles across Android flagships, iPhones, Pixels, Raspberry Pi 5, and Chromebooks, keeping user controls clean (**`Eco / Balanced / Max`**) with zero CLI flag clutter.

---

## 4. Interfaces & Quickstart

### A. Tarkh Desktop v2.1 (Pure Rust · 1.7 MiB · Linux / macOS / Windows / Raspberry Pi 5)

Zero-dependency **`1.7 MiB`** pure-Rust binary connecting over USB-C (1-Tap Pairing) to your phone, LAN to Raspberry Pi 5 (`8 GB` & `16 GB`), or directly to local `quanta_core`, with 1-click **Auto-Tune**, isolated `~/TarkhWorkspace`, **1-Click Turnkey Gallery Bundles** (including remote USB-C phone downloads), **`256K` remote context support**, **clean Desktop teardown** (zero orphan child processes), **Web Search & Deep Research Harness V2**, **Auto-Compact (`80%` + `/compact`)**, 1-Click GitHub Benchmark & Bug Reporting, live diagnostic cockpit (decode sparkline, per-core MHz, KV RAM, Watts/°C), **Lazy Vision (`mmproj`, `0 ms`/`0 MiB` boot)**, and 16-language UI + optional STT:

```bash
# 1-Line Linux Installer (x86_64 & ARM64: prebuilt SHA-256 verified + native fallback)
curl -fsSL https://raw.githubusercontent.com/RubenTorney/tarkh/main/bin/install-linux.sh | bash

# Or build from source on Linux / macOS / Windows / Pi 5
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

Prebuilt **macOS Apple Silicon** binaries (`Tarkh-macOS-arm64.app.zip`, `quanta_core-macos-arm64`, `tarkh-desktop-macos-arm64`) are attached directly to [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest). Full Desktop guide: **[docs/DESKTOP-GUIDE.md](docs/DESKTOP-GUIDE.md)**.

### B. Android App, Installing Tarkh on iPhone / iPad (`.ipa`) & Raspberry Pi 5

- **Android (`quanta_app/`)**: Download the arm64 APK from [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest), open **Models → Tarkh v2 Champions**, and tap **Download Bundle** for a **1-Click Turnkey Gallery Bundle** (`ForegroundService` resumable downloads, Qwen4's turnkey bundle automatically includes Base + PLE + `DFLASH-2` + **Lazy Vision `mmproj`** at `0 ms`/`0 MiB` idle). See [docs/APP-GUIDE.md](docs/APP-GUIDE.md) and [docs/USB-COMPUTE-SERVER.md](docs/USB-COMPUTE-SERVER.md).
- **Raspberry Pi 5 (`8 GB` & `16 GB`)**: 1-command installer `bash bin/install-raspberry-pi.sh` or local `quanta_core --serve` + `tarkh-desktop` (including automatic `TARKH-MFlashKV-Edge v2`, **`7.96 t/s` JSON @ `128K`**, `kv 70.6 MiB`, `0` swap on Pi 5 16 GB). See [docs/RASPBERRY-PI.md](docs/RASPBERRY-PI.md).

#### Installing Tarkh on iPhone / iPad (`.ipa`)

Every GitHub Release attaches **`Tarkh-iOS-arm64-unsigned.ipa`** (built natively on Apple Silicon via Xcode with `QuantaCore.xcframework`, Jetsam-safe `os_proc_available_memory()` hot-expert pooling, and automatic `APFS` `TARKH-MFlashKV-Edge v2`):

1. Download **`Tarkh-iOS-arm64-unsigned.ipa`** from [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest).
2. Sideload in ~2 minutes using **[AltStore](https://altstore.io/)**, **[SideStore](https://sidestore.io/)**, or **[Sideloadly](https://sideloadly.io/)** with a **free Apple ID** (no jailbreak and no paid Apple Developer account required).
3. Trust your Apple ID certificate in **Settings → General → VPN & Device Management** (and enable Developer Mode on iOS 16+ if prompted).
4. **Recommended models by iOS RAM**: **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** fits **8 GB iPhones** (iPhone 15 Pro / 16 / 16 Pro); **`Qwen4-35B-A3B`** requires **12+ GB RAM devices** (iPhone 17 Pro / M-series iPads). Full details & Xcode build instructions: [docs/FAQ.md](docs/FAQ.md#6-installing-tarkh-on-iphone--ipad-ipa) and [docs/IOS-EXPERIMENTAL.md](docs/IOS-EXPERIMENTAL.md).

### C. Tarkh CLI: To Be Announced (TBA)

Interactive terminal chat (**Tarkh CLI**) is deferred from Tarkh v2.0 and will return in a future release (**To Be Announced**). In v2.0, use **Tarkh Mobile**, **Tarkh Desktop**, or the local OpenAI-compatible engine server (`quanta_core --serve`). See [docs/ROADMAP.md](docs/ROADMAP.md).

---

## Documentation Index

| Guide | Description |
|---|---|
| **[docs/FAQ.md](docs/FAQ.md)** | **Frequently Asked Questions** (`S/M/L/XL` tiers, `qwen4_ple.tarkh`, lossless drafters, `256K` KV, iPhone `.ipa` install, thermals) |
| [docs/QUALITY-PAPER-v2.md](docs/QUALITY-PAPER-v2.md) | **Multi-Benchmark Quality & Mobile Pareto Report** (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, teacher-forced `WT2 KLD/PPL`, v2.1 `L`/`XL`) |
| [benchmarks/QUALITY-PROTOCOL.md](benchmarks/QUALITY-PROTOCOL.md) | Open deterministic quality evaluation protocol (`seed=42`, `run_quality_eval_v2.py`) |
| [docs/TARKH-FORMAT.md](docs/TARKH-FORMAT.md) | `TARKH001` (`TVQ + PV-Tuning`) format, Quanta Hot-Expert RAM Pool & 256K KV architecture |
| [docs/EVALUATION-PROTOCOL.md](docs/EVALUATION-PROTOCOL.md) | Complete quality, teacher-forced KL divergence, 16-task tool-calling & transparent speed protocol |
| [docs/DESKTOP-GUIDE.md](docs/DESKTOP-GUIDE.md) | Tarkh Desktop v2.0 guide (Linux, macOS, Windows & Raspberry Pi 5 8 GB / 16 GB) |
| [docs/APP-GUIDE.md](docs/APP-GUIDE.md) | Android mobile app guide (16 languages, Deep Research V2, Auto-Compact, 1-tap Vision, profiles) |
| [docs/USB-COMPUTE-SERVER.md](docs/USB-COMPUTE-SERVER.md) | Turn your phone into a 1-Tap Paired USB-C / LAN / Bluetooth AI server |
| [docs/RASPBERRY-PI.md](docs/RASPBERRY-PI.md) | Native Raspberry Pi 5 (8 GB & 16 GB) setup, live numbers & Cortex-A76 tuning |
| [docs/IOS-EXPERIMENTAL.md](docs/IOS-EXPERIMENTAL.md) | iPhone / iOS `QuantaCore.xcframework` native `.tarkh` build & Jetsam-safe guide |
| [docs/PHONE-COOLING-GUIDE.md](docs/PHONE-COOLING-GUIDE.md) | Practical passive/active desk cooling guide for sustained smartphone inference |
| [benchmarks/PROTOCOL.md](benchmarks/PROTOCOL.md) | Tarkh Transparent Benchmark Protocol v2.0 specification |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Tarkh v2.x roadmap (`Tarkh CLI` TBA, v2.1 speed & quality-gated compact variants, auto-profiles) |
| [docs/archive/v1/](docs/archive/v1/README-v1.3.1.md) | Archived Tarkh v1.0–v1.3.1 legacy README & benchmark charts |

---

## Contributors 🙏

A huge thank you to everyone who has contributed code, fixes, bug reports, and real-device benchmarks to Tarkh 🙏

<a href="https://github.com/RubenTorney/tarkh/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=RubenTorney/tarkh" alt="Tarkh Contributors" />
</a>

- **[@dpthinker-ai](https://github.com/dpthinker-ai)**: Lossless `T>0` SpecInfer-Tree, 11x NEON sampler, Android live-frequency core pinning, `Auto(0)` decode threads & Vulkan decode toggle (PR [`#46`](https://github.com/RubenTorney/tarkh/pull/46), PR [`#47`](https://github.com/RubenTorney/tarkh/pull/47))
- **[@david01570](https://github.com/david01570)**: Clean OpenAI-compatible remote API payload (Groq / hosted endpoints) & advertised context-window detection while preserving LAN / Tailscale engines (PR [`#53`](https://github.com/RubenTorney/tarkh/pull/53))
- **[@Vert53](https://github.com/Vert53)**: Inkling short-context greedy token drift fix in speculative verification (PR [`#22`](https://github.com/RubenTorney/tarkh/pull/22))
- **Community testers & issue reporters**: **[@hiandy168](https://github.com/hiandy168)** (`#36`), **[@gomszab](https://github.com/gomszab)** (`#14`), and everyone sharing real-hardware logs and feedback!

Want to contribute? PRs, real-hardware benchmarks, and bug reports are always welcome (see [CLA.md](CLA.md) and [docs/ROADMAP.md](docs/ROADMAP.md)).

---

## License

Tarkh v2.0 uses a transparent **Open Source + Commercial Dual License** (Copyright (c) 2026 [Ruben Torney](https://rubentorney.com)):

- **Engine, Mobile & Desktop (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`)**: Dual-licensed under **[GNU AGPL-3.0-or-later](LICENSE)** (100% free and open source for individuals, researchers, and AGPL-compatible open-source projects) **OR** a **[Tarkh Commercial & OEM License](COMMERCIAL-LICENSE.md)** (for closed-source apps, iOS/Android App Store embedding, OEM/SoC pre-installation, or commercial SDK integration).
- **Transparent Benchmark Protocol, Docs & `TARKH001` Spec (`benchmarks/`, `docs/`)**: Permissively licensed under **[Apache-2.0](benchmarks/LICENSE)** so anyone can audit, reproduce, and build compatible tooling freely.
- **Model Weights (`RTorney/*` on Hugging Face)**: Derived quantized weights retain their respective upstream model licenses (`Qwen4`, `Inkling-2`, `MiniCPM5`, `Nanbeige4.3`).
- **Contributions & Attributions**: See [CLA.md](CLA.md) and [NOTICE](NOTICE).
