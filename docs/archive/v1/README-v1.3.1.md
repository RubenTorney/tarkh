<p align="center">
  <img src="../../screenshots/app-icon.png" width="88" alt="Tarkh Monochrome App Icon" />
</p>

<h1 align="center">Tarkh — Private On-Device AI Engine, Mobile App, Desktop &amp; Raspberry Pi 5</h1>

<p align="center">
  <strong>English</strong> ·
  <a href="../../i18n/zh-CN/README.md">简体中文</a> ·
  <a href="../../i18n/zh-TW/README.md">繁體中文</a> ·
  <a href="../../i18n/ja/README.md">日本語</a> ·
  <a href="../../i18n/ko/README.md">한국어</a> ·
  <a href="../../i18n/fr/README.md">Français</a> ·
  <a href="../../i18n/es/README.md">Español</a> ·
  <a href="../../i18n/pt/README.md">Português</a> ·
  <a href="../../i18n/ru/README.md">Русский</a> ·
  <a href="../../i18n/de/README.md">Deutsch</a> ·
  <a href="../../i18n/it/README.md">Italiano</a> ·
  <a href="../../i18n/vi/README.md">Tiếng Việt</a> ·
  <a href="../../i18n/id/README.md">Bahasa Indonesia</a> ·
  <a href="../../i18n/th/README.md">ไทย</a> ·
  <a href="../../i18n/hi/README.md">हिन्दी</a> ·
  <a href="../../i18n/ar/README.md">العربية</a>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.1%20ARM64%20(19.7%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v1.3.1 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
</p>

**Tarkh `v1.3.1`** is a self-contained private AI ecosystem powered by our zero-dependency C++20 ARM64 inference engine (`quanta_core v6.3`, `2.2 MiB`), Swiss-monochrome **16-language** Android app (`quanta_app/`, `19.68 MB` slim ARM64 APK), embedded zero-install **16-language USB-C Web UI**, **pure-Rust `tarkh-desktop` (`700–747 KB` static binary)**, and **native Raspberry Pi 5 (16 GB)** acceleration — with **four native C++20 architectures**, a curated **Mobile Model Gallery beating Unsloth Dynamic 2.0**, **Vulkan KGSL non-swappable UMA RAM locking (`0.0 MiB` swap)**, **USB-C / Bluetooth Continuity**, **zero cloud calls, and zero API keys**:

1. **`Nanbeige4.3-3B` (Native Looped 44L Engine + Tarkh Boost)** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF): Zero-pruning `2.46 GiB` `Mobile-GSQ-Q4_0` + `469 MiB` prepacked DFlash2 block-8 drafter (`0.01 s` boot, `0-ULP` lossless) reaching **`80.42%` macro** (**`100%` Tool-Call**, **`84.2%` MBPP+**, **`87.3%` GSM8K**), **`19.9 tok/s`** on Galaxy S24 Ultra, and **`6.61 tok/s`** on Raspberry Pi 5.
2. **`Qwen4-35B-A3B` (`quanta_core v6.3` Turbo · 0%-Pruned `256E-Unpruned` + `96E-Turbo` + Native Vision)** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF): **`8.9 / 10`** live quality on a stock **12 GB Galaxy S24 Ultra** (`5,900 MiB` KGSL lock, `prepack=1` → **`17.83 tok/s`** `B=1` / **`16.30`** Exact JSON / **`16.68–17.06 tok/s`** live SSE on `256E-Unpruned` `0%` pruned, and **`67.02 tok/s`** `pp128` / **`32.34`** CLI MTP / **`25.73`** live DF2 / **`22.32`** live MTP `+56.4%` on `96E-Turbo`), **`15.20 tok/s` CLI / `14.41 tok/s` live SSE native on Raspberry Pi 5 (16 GB)** (`+95%` vs `v4`, `0` swap), plus native `quanta_core --mmproj` **Qwen4 Vision** toggle (`Fixes #6`).
3. **`MiniCPM5-15B-A2.5B` (0%-Pruned `160E-Hybrid8L-1KChat-v13PV`)** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF): `5.74 GiB` 100% locked in Vulkan KGSL RAM (`-31.0%` KLD, **`8.8 / 10`**) hitting **`24.13 tok/s`** short · **`15.69 tok/s` @ `16K`** (`3.23×`) · **`12.84 tok/s` @ `32K`** via MSA-2 + `K8V4`.
4. **`Inkling-2-Mini` (`128K` RAM-Resident `Q4_0` KV)** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile): Compact `3.17–3.27 GiB` looped MoE (`28.5 tok/s` `B=1`, **`19.3 tok/s` @ `128K`** with `0 MiB` disk spill) + opt-in 1-pass LoRA Self-Speculative packs (`89.5%–92.6%` exact acceptance).
5. **Tarkh Mobile Agent Gallery (10+ Trained Sub-5B Models)** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF): Distilled & QAT-trained mobile GGUFs (`0.40–5.03 GB`) across Qwen3, Qwen3.5, Ministral-3, Granite-4.0, Phi-4-mini, Llama-3.2, Gemma-3, SmolLM3, LFM2.5, and `Tarkh-Slides-0.8B` (offline PPTX), beating official Unsloth Dynamic 2.0 by **`+11.6` to `+35.6` TPAI points** at equal or smaller size.

<p align="center">
  <img src="reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Tarkh v1.3.1 Release Highlights" />
</p>

---

## What’s New in `v1.3.1`

- **Full 16-Language Localization (Asia & Global) across All Interfaces & Docs**: Complete native localization (`English`, `简体中文`, `繁體中文`, `日本語`, `한국어`, `Français`, `Español`, `Português`, `Русский`, `Deutsch`, `Italiano`, `Tiếng Việt`, `Bahasa Indonesia`, `ไทย`, `हिन्दी`, `العربية` RTL) with a **1-tap quick language switcher** in the Android top bar, embedded USB-C Web UI (`codec=full` default for native CJK/Asian/Cyrillic output), and Rust Desktop (`700 KB`), automatic OS locale detection, localized Android native services (`NativeStrings.kt`), and **39 localized docs** under [`docs/i18n/`](../../i18n/zh-CN/README.md).
- **Galaxy S24 Ultra (`12 GB`) `quanta_core v6.3` Verified Speedups (`96E-Turbo` & `256E-Unpruned`)**:
  - **`Qwen4-35B-A3B 256E-Unpruned` (`15.42 GiB`, `0%` pruned, `5,900 MiB` KGSL lock, `prepack=1`)**: **`17.83 tok/s`** CLI `B=1` (`98.7%` LRU, `0` majflt), **`16.30 tok/s`** JSON / **`12.07`** Python / **`10.68`** Math / **`9.38`** FR live SSE in `K=8` Exact mode, rising to **`16.68 tok/s`** Python (`+38.2%`) and **`17.06 tok/s`** Math (`+59.7%`) with zero-training `--moe-hot-bias 0.50` (`-27%` to `-46%` cold flash misses).
  - **`Qwen4-35B-A3B 96E-Turbo` (`10.10 GiB`, `prepack=1`)**: **`67.02 tok/s`** prefill `pp128` (`0` majflt), **`32.34 tok/s`** CLI MTP `k=4` + Flat-6 (`85.7%` acc), **`25.73 tok/s`** live HTTP SSE DFlash2 (`0.14 s` TTFT), **`24.02 tok/s`** live HTTP SSE MTP Flat-6 (`0` swap), and **`22.32 tok/s`** live HTTP SSE MTP `K=8` Exact (**`+56.4%`** over Wave 7 `14.27 tok/s`).
- **Even Slimmer ARM64 APK (`19.68 MB`)**: Tree-shaken vector icons & split debug symbols pack all 16 languages + Dual-ISA `quanta_core v6.3` + 16-language embedded Web UI into **`19.68 MB` (`18.77 MiB`)** — smaller than `v1.3.0`.
- **Native `Nanbeige4.3-3B` Looped 44L Engine (`quanta_core/nanbeige.hpp`) + Tarkh Boost**: Full 22×2 looped Transformer (`44` logical layers) with `148× TileQ4_0_4r` NEON SDOT / `i8mm` kernels + prepacked `DF2P` DFlash2 block-8 speculative decoding (`0.01 s` boot, `0-ULP` lossless) — **`19.9 tok/s`** on Galaxy S24 Ultra (`3.67×` over `B=1`) and **`6.61 tok/s`** on Raspberry Pi 5 (`3.46×`).
- **Native Raspberry Pi 5 (16 GB) Support & `v6.3` Turbo Engine**: `Qwen4-35B-A3B 256E-Unpruned` (`0%` pruned) reaches **`15.20 tok/s`** CLI peak and **`14.41 tok/s`** live HTTP SSE (`0.32 s` TTFT, `77.5%–87.5%` MTP accept, `0` swap) on stock Pi 5 ARM Cortex-A76 (`2.4 GHz`) via block-interleaved DOTPROD kernels, Flat-6 MoE routing, 3-stage lazy `lm_head`, and full server MTP prompt KV-sync. Includes 1-command installer [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) and prebuilt static musl `aarch64` (`747 KB`) & `armv7` (`723 KB`) binaries.
- **Pure-Rust `tarkh-desktop v1.3.1` (`700 KB` static Linux binary, zero crates)**: 3-pane Swiss-monochrome **16-language** desktop workspace & OpenAI gateway featuring **live `⚡ KV Cache %` telemetry**, Think OFF default, `@file` context pinning, clean temp-folder workspace isolation, and 1-click connection to your phone (USB-C / Bluetooth), Raspberry Pi 5, or local `quanta_core`.
- **Upgraded Embedded USB-C Web UI + Built-In Model Gallery**: Plug your phone into any PC over USB-C and open `http://127.0.0.1:8080/` — zero install, 16-language switcher, floating rounded Swiss-monochrome banners, full dark/light toggle, and an embedded **11-model Gallery** to inspect/switch models directly from your browser.
- **Simplified 2-Mode Tarkh Continuity (`[ Host | Client ]`)**: Connect two Android devices (e.g., Galaxy S24 Ultra → Galaxy Tab) over **Bluetooth Classic SPP / BLE** — low battery, zero Wi-Fi hotspot drain, works even in Airplane mode.
- **Qwen4-35B Native Vision (`quanta_core/qwen4_vision.hpp`, `Fixes #6`)**: Built-in 27L ViT `mmproj-Qwen4-35B-A3B-Q8_0.gguf` support directly inside `quanta_core` (`2.93 s` image encode on Pi 5) with a 1-tap Vision eye toggle in the composer.
- **Vulkan KGSL Non-Swappable UMA RAM Lock (`--vk-lock`)**: Locks `4.5–6.06 GiB` in GPU-driver `HOST_CACHED` UMA memory on unrooted Android (`VmSwap = 0.0 MiB`, `+31.5%` to `+53.4%` throughput, `2.8×–4.5×` faster TTFT).
- **Apple Silicon (macOS / iOS — *Experimental build · ready to test*)**: In-process C-ABI (`QuantaCore.xcframework`) compiled and verified on `macos-15` CI across all four engines (`Qwen4`, `MiniCPM5`, `Inkling-2`, `Nanbeige4.3`). See [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md).

---

## New Interfaces & Live `1.0×` Real-Time Captures

### 1. Native Raspberry Pi 5 (16 GB) — `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` Pruned) at `15.20 tok/s` CLI / `14.41 tok/s` Live SSE

<p align="center">
  <a href="../../screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB streaming 0%-pruned Qwen4-35B-A3B live at 14.41 tok/s (1.0x real time, quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · 1.0× Real-Time Live SSE</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> streaming live at <code>14.41 tok/s</code> server (<code>0.32 s</code> TTFT, <code>77.5%</code> MTP accept, <code>15.20 tok/s</code> CLI peak, <code>0</code> swap, <code>2400 MHz</code>) · <a href="../../screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">Watch 1.0× Telemetry MP4</a> · <a href="../../screenshots/tarkh-v13-launch-x-square.mp4">Watch Full v1.3.0 Launch Film</a></sub>
</p>

<p align="center">
  <img src="reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Qwen4-35B-A3B 0% Pruned quanta_core v4 to v6.3 Speedup on Raspberry Pi 5" />
</p>

<p align="center">
  <img src="reports/qwen4_mobile_s24ultra_speed.svg" width="100%" alt="Qwen4-35B-A3B quanta_core v6.3 Speedups on Samsung Galaxy S24 Ultra (96E-Turbo and 256E-Unpruned 0% Pruned)" />
</p>

### 2. Zero-Install USB-C Web UI & Embedded Model Gallery (Served Directly by Your Phone)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.0 USB-C Web UI Light Mode with floating rounded banners" /></a><br/>
      <sub><b>USB-C Web UI (Light Mode)</b> — Zero-install browser workspace served over USB-C · <a href="../../screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">Watch 1.0× Live MP4</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.0 USB-C Web UI Built-in Model Gallery" /><br/>
      <sub><b>Built-In Web Model Gallery</b> — Browse &amp; switch Tarkh mobile models directly from your PC browser (<a href="../../screenshots/v13-webui-usbc-dark.png">Dark Mode</a>)</sub>
    </td>
  </tr>
</table>

### 3. Pure-Rust `tarkh-desktop v1.3.1` (`700 KB` Static Binary, 16 Languages, `⚡ KV Cache %` Telemetry)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.1 Light Mode with KV Cache telemetry" /></a><br/>
      <sub><b>Tarkh Desktop (Light Mode)</b> — 3-pane workspace + live <code>⚡ KV Cache %</code> · <a href="../../screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">Watch 1.0× Live MP4</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.1 Dark Mode" /><br/>
      <sub><b>Tarkh Desktop (Obsidian Dark)</b> — Pure Rust std, <code>700 KB</code> x86_64 / <code>747 KB</code> Pi 5 aarch64 (<a href="../../../tarkh_desktop/README.md">Desktop Docs</a>)</sub>
    </td>
  </tr>
</table>

### 4. New 16-Language Interfaces (`简体中文` · `日本語` · `한국어` · `Русский` · `العربية` RTL &amp; More)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="../../screenshots/i18n/webui-zh.png" width="100%" alt="Tarkh v1.3.1 Embedded USB-C Web UI in Simplified Chinese" /><br/>
      <sub><b>USB-C Web UI (简体中文)</b> — 1-tap header switcher, auto-detect locale, <code>codec=full</code> default (<a href="../../screenshots/i18n/webui-ja.png">日本語</a> · <a href="../../screenshots/i18n/webui-ko.png">한국어</a> · <a href="../../screenshots/i18n/webui-ar.png">العربية</a>)</sub>
    </td>
    <td align="center" width="50%">
      <img src="../../screenshots/i18n/desktop-zh.png" width="100%" alt="Tarkh Desktop v1.3.1 in Simplified Chinese" /><br/>
      <sub><b>Tarkh Desktop (简体中文)</b> — Native 16-language workspace + full Arabic RTL mirroring (<a href="../../screenshots/i18n/desktop-ja.png">日本語</a> · <a href="../../screenshots/i18n/desktop-ru.png">Русский</a> · <a href="../../screenshots/i18n/desktop-ar.png">العربية</a>)</sub>
    </td>
  </tr>
</table>

### 5. Tarkh Android App UI (`19.68 MB` Slim ARM64 APK · 16 Languages)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.0 Android Models Hub and RAM-Aware Gallery" /><br/>
      <sub><b>RAM-Aware Models Hub</b> — Auto-fits 6–24 GB devices with live capability badges</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.0 Share Compute via USB-C and Bluetooth" /><br/>
      <sub><b>Share Compute (USB-C &amp; BT)</b> — 1-tap OpenCode, Cline, Claude Code &amp; Web UI</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.0 Obsidian Dark Chat UI" /><br/>
      <sub><b>Obsidian Dark Workspace</b> — Offline chat, Vision toggle, PDF/PPTX export &amp; Continuity</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — Quality & Speed Benchmarks

Built natively into `quanta_core/nanbeige.hpp` (`22×2 = 44` looped layers, `TileQ4_0_4r` + `DF2P` DFlash2 block-8 drafter, `0%` pruned, `2.46 GiB`):

<p align="center">
  <img src="reports/tarkh_v13_nanbeige43_boost_bench.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost vs Official Base on 5 Benchmarks" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="reports/tarkh_v13_nanbeige43_s24_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost Speed on Samsung Galaxy S24 Ultra (19.9 tok/s)" />
    </td>
    <td width="50%">
      <img src="reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost Speed on Raspberry Pi 5 (6.61 tok/s)" />
    </td>
  </tr>
</table>

---

## Tarkh Mobile Agent Gallery vs. Official Unsloth Dynamic 2.0

Every compact agent in [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) is trained with Tarkh's quantization-aware distillation & model-soup pipeline and benchmarked head-to-head against official Unsloth Dynamic 2.0 GGUFs (also watch [`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](https://github.com/RubenTorney/tarkh/releases/latest)):

<p align="center">
  <img src="reports/tarkh_vs_unsloth_pareto_frontier.svg" width="100%" alt="Tarkh Mobile Agent Gallery Pareto Frontier vs Official Unsloth Dynamic 2.0" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="reports/tarkh_vs_unsloth_head2head_bars.svg" width="100%" alt="Direct Head-to-Head Benchmark Scores vs Unsloth Dynamic 2.0" />
    </td>
    <td width="50%">
      <img src="reports/tarkh_cross_architecture_proof.svg" width="100%" alt="Cross-Architecture Proof Across 10 Model Families" />
    </td>
  </tr>
</table>

<p align="center">
  <img src="reports/tarkh_slides_2b_benchmark.svg" width="78%" alt="Tarkh-Slides Offline Enterprise PPTX Model Benchmark" />
</p>

---

## Model Lineup (100% Aligned with Hugging Face)

### 1. `Nanbeige4.3-3B` (Looped 44L) — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *(New `v1.3.0`)*

| Artifact (Live on HF) | Size | Pruning | 5-Bench Quality (`Macro` / `Tool-Call` / `MBPP+`) | Galaxy S24 Ultra (`--vk-lock`) | Raspberry Pi 5 (16 GB) |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% `0-ULP` lossless** | `0.01 s` boot · `acc 66–77%` | `0.01 s` boot · `520 ms` verify |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B Hybrid MoE + Gated DeltaNet + Flash-Streamed PLE (`0 MiB` RAM for the 160M-row n-gram table) + Native Dec-7 MTP / DFlash2 / Native Vision (`quanta_core/qwen4_vision.hpp`):

| Model / Companion (Live on HF) | Disk / Active RAM | Pruning | Quality (`Live` / `Blind PPL`) | S24 Ultra (`quanta_core v6.3`) | Raspberry Pi 5 (`v6.3` Turbo) |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`5.90 GiB`** *(`--vk-lock`)* | **`0%` (`256E`)** | **`8.9 / 10`** *(0% pruned)* | **`17.83`** `B=1` · **`16.30`** JSON · **`16.68–17.06`** Live SSE *(HB)* | **`15.20 tok/s`** CLI · **`14.41`** Live SSE (`0` swap) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | Fits 8–16 GB ARM64 |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`67.0`** `pp128` · **`32.34`** CLI MTP · **`25.73`** Live DF2 · **`22.32`** Live MTP | **`13.10 tok/s`** (`+MTP`, `3.53 GiB` RAM) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | 16 GB Phones / GPUs / Apple Silicon | `132.6–168.0 tok/s` on RTX 3090 |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% bit-exact** | **`10.91`** Python · **`15.08`** Edit (`-218 MiB`) | Recommended Mobile MTP Drafter |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% bit-exact** | `1.92×` CPU | **`15.20 tok/s`** Pi 5 (`87.5%` acc · `23.6 ms` draft) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | Native Vision / DF2 | 1-tap Vision (`Fixes #6`) · `2.02×` DF2 | **`2.93 s`** 256×256 ViT encode on Pi 5 |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| Model / Companion (Live on HF) | Size / Active RAM | Pruning / `K` | Blind KLD | S24 Ultra Short / `16K` / `32K` (`0` swap) | Live Quality | Target Device |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **12 GB Flagships — Coding & `32K` Champion** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **12 GB Phones — Peak Raw Speed** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | Lookahead | 2-layer expert prefetcher | Lossless | Optional streaming prefetcher |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| Model / Companion (Live on HF) | Size | Pruning / `K` | Blind KLD / Top-1 | S24 Ultra `4K` (`B=1` / `pp256`) | S24 Ultra `128K` (`0` spill) | Target Device |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(`5.18 GiB` free)* | **6–12 GB Phones (`128K` Speed)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(`4.97 GiB` free)* | **8–12 GB Phones (Compact Quality)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | `61.7 tok/s` on RTX 3090 | *16 GB+ only* | **16 GB+ Phones, Pi 5, Desktop GPU** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% lossless** (`@tarat_211`) | **`89.5%–92.6%`** acc CPU · **`83.5%`** S24U | Bit-exact SWA KV rollback | Opt-in `--self-spec-lora` |

---

### 5. Curated Sub-5B Mobile Agent Gallery — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *(New `v1.3.0`)*

| Model (1-Tap inside Tarkh Models Hub &amp; USB-C Web Gallery) | Size | Highlight Score vs. Unsloth Dynamic 2.0 | RAM Tier |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`** (`+35.6` vs Unsloth 0.6B — beats Unsloth 2B!) · `62 tok/s` S24U | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20 (`98.5` FR) · `47.9 tok/s` S24U | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · `37 tok/s` S24U | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · `22 tok/s` S24U | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · compact hybrid agent | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`** (`+11.6` to `+26.2` vs Unsloth) | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`** (`+13.4` vs Unsloth) | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · `90%` HumanEval (`Phi-4-mini`) | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## Continuity & Compute Architecture (USB-C · Bluetooth · Raspberry Pi 5 · Tarkh Desktop)

<p align="center">
  <img src="reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity Architecture — USB-C Web UI, Bluetooth Tablet Pairing, Tarkh Desktop, and Raspberry Pi 5" />
</p>

<p align="center">
  <img src="reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Tarkh v1.3.1 MSA-2 and QSA Long-Context Scaling on Samsung Galaxy S24 Ultra" />
</p>

- **Full App User Guide**: [docs/APP-GUIDE.md](../../APP-GUIDE.md)
- **Compute Server (USB-C Web UI, Bluetooth RFCOMM, OpenCode / Claude Code / Cline)**: [docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64 (Native Qwen4 + Nanbeige + Gateway)**: [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md)
- **Open & Reproducible Benchmark Protocol (1-Command Verification + Community Hardware Reports)**: [benchmarks/PROTOCOL.md](../../../benchmarks/PROTOCOL.md) · [`run_transparent_bench.py`](../../../benchmarks/README.md) · [Submit Your Hardware Benchmark](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml)
- **Pure-Rust Heavy Client (`tarkh-desktop`)**: [tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon (iOS / iPadOS / macOS — *Experimental build · ready to test*)**: [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md)

---

## Install & Run in 60 Seconds

1. **Android App (`19.68 MB` Slim ARM64 APK · 16 Languages)**: Download `Tarkh-v1.3.1-arm64.apk` from [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (Dual-ISA `i8mm` + portable ARM64 auto-dispatch).
2. **Add Models (Gallery or Zero-Copy Drop Folder)**: Browse **Tarkh → Models** to download from the RAM-aware gallery (`Nanbeige4.3-3B Tarkh Boost`, `Tarkh-Agent-Mobile-GGUF`, `Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini`), or drop `.gguf` files straight into `/Android/media/dev.quanta.quanta_app/models/` and tap **Rescan**.
3. **Connect PC, Tablet, or Raspberry Pi 5**:
   - **USB-C Web UI (Zero Install · 16 Languages)**: Plug phone via USB-C, run `adb forward tcp:8080 tcp:8080`, and open `http://127.0.0.1:8080/` in any desktop browser.
   - **Tarkh Desktop (`700 KB` static Linux binary · 16 Languages)**: `./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **Bluetooth Continuity (Phone ↔ Tablet / PC)**: Open **Tarkh Continuity (`Host | Client`)** or run `python3 bin/tarkh-bridge.py --bt auto --port 8080`.
   - **Raspberry Pi 5 (16 GB)**: `./bin/install-raspberry-pi.sh` or launch `quanta_core` natively (`15.20 tok/s` CLI / `14.41 tok/s` live SSE Qwen4-35B, `6.61 tok/s` Nanbeige4.3-3B).

---

## Building from Source & Verification Gates

```bash
# 1. Build Dual-ISA ARM64 Android engines (libquanta_core.so + libquanta_core_i8mm.so, NDK 28)
./bin/build-quanta-core.sh

# 2. Run host C++20 unit tests (35/35 kernels + Nanbeige looped 44L + BPE + Qwen4 Vision + Inkling self-spec)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Verify Apple Silicon C-ABI syntax, Bluetooth TKBT bridge & pure-Rust Tarkh Desktop self-test
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.1 && ./dist/desktop-v1.3.1/tarkh-desktop-linux-x86_64 --self-test

# 4. Run Flutter static analysis (0 issues), test suite (78/78 PASS), and slim <20 MB ARM64 APK build
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
