<p align="center">
  <img src="docs/screenshots/app-icon.png" width="88" alt="Tarkh Monochrome App Icon" />
</p>

<h1 align="center">Tarkh — Private On-Device Mobile AI &amp; USB-C Compute Engine</h1>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.2.0%20Dual--ISA%20ARM64-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v1.2.0 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(0%25%20Pruned)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
  <a href="docs/APP-GUIDE.md"><img src="https://img.shields.io/badge/App%20Guide-Install%20%26%20Setup-52525B?style=for-the-badge" alt="Tarkh App Guide"/></a>
</p>

**Tarkh `v1.2.0`** is a self-contained mobile LLM runtime (`quanta_core/`, `2.2 MiB` zero-dependency C++20 Dual-ISA ARM64 engine) and monochrome offline-first Android workspace app (`quanta_app/`) supporting **three native mobile MoE architectures** directly on 8–16 GB smartphones — with **zero cloud calls, zero API keys, and zero swap**:

1. **`Qwen4-35B-A3B`** — 35B Hybrid MoE + Gated DeltaNet + Vision + Flash PLE (**`58.0 tok/s`** prefill, **`28.8 tok/s`** live HTTP + DFlash2, **`30.7 tok/s`** Zero-RAM Suffix Wide-32, **`0.06 s`** cold boot).
2. **`MiniCPM5-15B-A2.5B`** *(New in `v1.2.0`)* — 15B Sparse MoE (**0% pruned, `160E`**) in `5.10 GiB` (**`27.5–29.5 tok/s`** pure `B=1`, **`23.9 tok/s` at `32K`**, highest 12 GB coding & C++ debugging quality).
3. **`Inkling-2-Mini`** — Ultra-compact `3.17–3.27 GiB` looped MoE with **RAM-resident `Q4_0` KV up to `128K` context (`0 MiB` disk spill)** (**`28.5 tok/s`** `B=1`, **`37.1 tok/s`** Adreno hybrid prefill, **`19.3 tok/s` at `128K`** with `5.18 GiB` RAM still free).

<p align="center">
  <img src="reports/tarkh_v12_three_engines_speed.svg" width="100%" alt="Tarkh v1.2.0 Three Native Mobile Engines — Galaxy S24 Ultra Speed & Memory" />
</p>

---

## What’s New in `v1.2.0`

- **Three Complete Native Engines (`Qwen4-35B-A3B` · `MiniCPM5-15B-A2.5B` · `Inkling-2-Mini`)**: Dedicated ARM64 NEON SDOT / `i8mm SMMLA` + T-MAC `Q2_0_SYM` kernels with zero external runtime dependencies.
- **Dual-ISA Android ARM64 APK**: Bundles both portable `libquanta_core.so` (`armv8.2-a+dotprod+fp16`) and flagship `libquanta_core_i8mm.so` (`armv8.6-a+i8mm`) with automatic `/proc/cpuinfo` dispatch at launch.
- **ADPF 6-Thread PowerHAL Boost**: Reliably registers all 6 performance-core workers (`target=10 ms`) to prevent mid-generation Android scheduler downclocking.
- **RAM Reservation Slider (`--ram-reserve-mib`)**: Pins dense core + hot experts into protected `RssAnon` memory with a 72% ZRAM-safe auto-cap, eliminating Android `kswapd` eviction stalls.
- **1-Tap Vision (`mmproj`) Toggle & Pictogram**: Automatically detects imported `mmproj-*.gguf` projectors and lets you toggle image input on demand directly in the chat bar.
- **Exact BPE Code Pre-Tokenizer (`19/19` C++ Tests)**: Full `llama-vocab.cpp` parity for `qwen4`, `minicpm5`, and `inkling2` (`size_t`, `std::vector<int>&`, indentation, single-digit splits, `ignore_merges`).
- **Monochrome Swiss Design System & Icon**: Clean obsidian/paper light & dark themes, pure monochrome icon, and unified visual hierarchy across app and documentation.
- **Apple Silicon iOS / iPadOS / macOS C-ABI (`QuantaCore.xcframework`)**: Verified green on `macos-15` CI across all 3 engines and `19/19` kernel tests ([docs/IOS-EXPERIMENTAL.md](docs/IOS-EXPERIMENTAL.md)).

---

## Live Quality & Speed Matrix (Samsung Galaxy S24 Ultra, 12 GB RAM)

Beyond blind perplexity/KLD, every mobile model is evaluated on **real live answers generated on-device** across 5 prompts (*French Tech*, *Python Binary Search*, *French Train Math*, *1789 History*, *C++ `size_t` Underflow Debug*):

<p align="center">
  <img src="reports/tarkh_v12_quality_vs_speed.svg" width="100%" alt="Tarkh v1.2.0 Real Quality Evaluation vs Mobile Speed" />
</p>

> **Honest Quality Finding — Pruning vs Coding Logic:** On a 12 GB phone (`~5.8–6.2 GiB` sustained zero-ZRAM ceiling), **0%-pruned models** (`MiniCPM5-15B 160E`, `Inkling Prism-Max 128E`, and `Qwen4 256E`) preserve strict C++/Python reasoning dramatically better than heavily pruned (`56–62.5%`) mobile variants — even when blind PPL looks close. Pick **0% pruned** when coding/debugging accuracy comes first, and **96E / 48E** when peak throughput or `128K` RAM headroom comes first.

---

## Model Lineup (100% Aligned with Hugging Face)

<p align="center">
  <img src="reports/tarkh_v12_model_picker_card.svg" width="100%" alt="Which Tarkh v1.2.0 Model Fits Your Device?" />
</p>

### 1. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B Hybrid MoE + Gated DeltaNet + Flash-Streamed PLE (`0 MiB` RAM for the 160M-row n-gram table) + Optional Vision & Speculative Drafters:

| Model / Companion (Live on HF) | Disk / Active RAM | Pruning | Blind PPL / KLD | S24 Ultra (`4K` Decode / `pp256`) | RTX 3090 (`llama.cpp`) | Target Device |
|---|---:|---:|---:|---:|---:|---|
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`28.8`** HTTP+DF2 · **`30.7`** Suf32 · **`58.0`** `pp256` | — | **12 GB Phones (Fastest 35B, `0.06 s` boot)** |
| [**`128E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Turbo-Q4Core-Q2-PV.gguf) | `11.16` / **`5.80 GiB`** | `50.0%` (`128E`) | `11.25` / `0.689` | Fits 12–16 GB (`--ram-reserve-mib 5600`) | — | **12–16 GB Phones (Higher Quality)** |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) | `11.92` / **`6.54 GiB`** | `50.0%` (`128E`) | **`10.91`** / `0.651` | 16 GB+ Phones / Tablets | **`132.6`** (`168.0` MTP) · **`4,546`** `pp2048` | **8 GB GPUs, 16 GB Phones & Macs** |
| [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `21.63` / **`10.90 GiB`** | **`0%` (`256E`)** | **`9.71`** / **`0.472`** | Desktop / 16–24 GB Devices | Fits 12–16 GB GPU | **Zero-Pruning Quality (12–16 GB VRAM / Macs)** |
| [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `212 MiB` | — | 100% lossless | **`2.02×` HTTP speedup** (`0.00 s` load) | — | Pre-packed `Q4PACK4R` drafter for Tarkh App |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`BF16`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf) | `586` / `861 MiB` | — | Vision | 1-tap Vision toggle in Tarkh App | Full Vision | On-device image understanding |
| [**`mtp-Qwen4-35B-A3B-Q4_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Q4_0.gguf) / [**`Q8_0`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Q8_0.gguf) | `1.12` / `1.87 GiB` | — | 100% lossless | Optional `--draft-model` | **`168.0 tok/s`** | Native MTP speculative drafter (`llama.cpp` / Tarkh) |

> **Wave 13 Staged Preview (Pending Public HF Upload):** `96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV` (`4.72 GiB` active, `EN PPL 12.29`, `ML-6Lang 15.31`, `18.8–20.9 tok/s` S24 Ultra, flat `15.0 tok/s` to `64K`) and **0%-pruned `256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV`** (finishing PerBlockPV training for 12–16 GB zero-pruning mobile inference).

---

### 2. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

Compact looped MoE with **RAM-resident `Q4_0` KV up to `128K` context (`0 MiB` disk spill)** and `27.3 MiB` paired EAGLE-3 + Hot-16k draft heads:

| Model / Companion (Live on HF) | Size | Pruning / `K` | Blind 100ch KLD / Top-1 | S24 Ultra `4K` (`B=1` / `EAGLE-3` / `pp256`) | S24 Ultra `128K` (`0` spill) | RTX 3090 (`pp426` / `tg128`) | Target Device |
|---|---:|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) *(+ [`turbo-eagle3`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/tarkh-v3-turbo-eagle3.q4_0.bin))* | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / `22.8` / **`36.1 tok/s`** | **`19.3 tok/s`** *(`5.18 GiB` free)* | `1,411` / **`69.9 tok/s`** | **6–12 GB Phones (Max Speed & `128K`)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) *(+ [`48e-eagle3`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/tarkh-v3-eagle3-48e.q4_0.bin))* | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / `20.2` / **`37.1 tok/s`** | **`16.2 tok/s`** *(`4.97 GiB` free)* | `1,411` / **`67.8 tok/s`** | **8–12 GB Phones (Best Compact Quality)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** *(K=8: `0.081` / `90.5%`)* | *Exceeds 12 GB Android cliff (~6.0 GiB)* | *16 GB+ only* | **`1,207`** / **`61.7 tok/s`** | **16 GB+ Phones, Pi 5 (16 GB), Desktop GPU** |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF) *(New in `v1.2.0`)*

Built natively into `quanta_core/minicpm5.hpp` (4-row NEON SDOT / `i8mm` `Q4_K`/`Q5_K`/`Q6_K` dense core + zero-padding Hybrid-4L slab + T-MAC `Q2_0_SYM` experts + Hot-32K `lm_head`):

| Model (Live on HF) | Size / Active RAM | Pruning / `K` | S24 Ultra `4K` / `16K` / `32K` (`B=1`, `majflt=0`) | S24 Ultra Prefill (`pp128` / `pp256` / `pp512`) | Live 5-Prompt Quality | Target Device |
|---|---:|---:|---:|---:|---:|---|
| [**`MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | `24.3` / **`26.1`** / `24.0 tok/s` | **`8.1 / 10`** *(C++ Debug `9.5/10`, Math `8.5/10`, FR `8/10`)* | **12 GB Flagships — Best Unpruned Speed & Code Quality** |

---

## Context Scaling (`4K → 128K` on Galaxy S24 Ultra)

<p align="center">
  <img src="reports/tarkh_v12_context_scaling.svg" width="100%" alt="Tarkh v1.2.0 Context Scaling 4K to 128K on Samsung Galaxy S24 Ultra" />
</p>

| Engine & Model | Active RAM | `4K` Decode | `16K` Decode | `32K` Decode | `64K` Decode | `128K` Decode | Prefill (`pp256`) | KV Spill / RAM Free |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Inkling-2-Mini v3-Turbo`** (`Q4 KV + Quest`) | `3.17 GiB` | **`28.5 tok/s`** | — | — | `16.4 tok/s` | **`19.3 tok/s`** | **`36.1 tok/s`** | `0 MiB` spill · `5.18 GiB` free |
| **`Inkling-2-Mini v3-Mobile`** (`Q4 KV + Quest`) | `3.27 GiB` | **`24.3 tok/s`** | — | — | `14.4 tok/s` | **`16.2 tok/s`** | **`37.1 tok/s`** | `0 MiB` spill · `4.97 GiB` free |
| **`MiniCPM5-15B 160E-Hybrid4L`** (`--ram-reserve-mib 5400`) | `5.10 GiB` | **`27.5–29.5 tok/s`** | **`25.5 tok/s`** | **`23.9 tok/s`** | — | — | **`26.1 tok/s`** | `majflt = 0` · `0 MB` I/O |
| **`Qwen4-35B 96E-BF16-Q4Core`** (`FP16 DeltaNet + K8V4`) | `4.72 GiB` | **`18.8 tok/s`** | — | **`15.4 tok/s`** | **`15.0 tok/s`** | — | **`39.4 tok/s`** | `0` swap · `0.47 s` load |
| **`Qwen4-35B 96E-Turbo-Q4Core`** (`Q4PACK4R + DF2`) | `4.74 GiB` | **`21.3–30.7 tok/s`** | — | — | — | — | **`58.0 tok/s`** | `0` swap · `0.06 s` load |

---

## Live `1.0×` Real-Time Captures (Unedited, Galaxy S24 Ultra)

<table>
  <tr>
    <td align="center" width="68%">
      <a href="docs/screenshots/qwen4-opencode-live-1x.mp4"><img src="docs/screenshots/qwen4-opencode-live-preview.png" width="100%" alt="Qwen4-35B-A3B Live in OpenCode over USB-C (1.0x real time)" /></a><br/>
      <sub><b>OpenCode over USB-C (1.0× Real Time)</b> — <code>18.3 tok/s</code> avg (<code>35.7 tok/s</code> DFlash2 bursts, <code>0.16 s</code> boot, <code>0</code> swap) · <a href="docs/screenshots/qwen4-opencode-live-1x.mp4">Watch MP4</a></sub>
    </td>
    <td align="center" width="32%">
      <a href="docs/screenshots/qwen4-light-app-live-1x.mp4"><img src="docs/screenshots/07-qwen4-light-mode.png" width="100%" alt="Tarkh Light Mode Live (1.0x real time)" /></a><br/>
      <sub><b>Tarkh Light Mode (1.0× Real Time)</b> — <code>20.9 tok/s</code> live, <code>1.1 s</code> prefill, <code>0</code> swap · <a href="docs/screenshots/qwen4-light-app-live-1x.mp4">Watch MP4</a></sub>
    </td>
  </tr>
</table>

---

## Install & Run in 60 Seconds

1. **Install the Android APK**: Download `tarkh-v1.2.0-android-arm64.apk` from [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (Dual-ISA `i8mm` + baseline ARM64 auto-dispatch).
2. **Import a Model**: Download any `.gguf` (+ optional `.pack` / `eagle3*.bin` / `mmproj-*.gguf`) from Hugging Face and import directly in **Tarkh → Models**.
3. **Auto-Calibrate & Chat**: Tap **Auto-Calibrate**, adjust the **RAM Reservation** slider if desired, and chat **100% offline** — or tap **USB Server** to drive **OpenCode / VS Code / Claude Code** over USB-C.

- **Full App User & Troubleshooting Guide**: [docs/APP-GUIDE.md](docs/APP-GUIDE.md)
- **USB-C Compute Server (VS Code / OpenCode / Claude Code)**: [docs/USB-COMPUTE-SERVER.md](docs/USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64**: [docs/RASPBERRY-PI.md](docs/RASPBERRY-PI.md)
- **Apple Silicon (iOS / iPadOS / macOS C-ABI)**: [docs/IOS-EXPERIMENTAL.md](docs/IOS-EXPERIMENTAL.md)

---

## Transparent & Reproducible Evaluation Protocol

1. **Blind Perplexity & KL-Divergence**: Evaluated on fixed blind multilingual & English corpora against the official BF16/NVFP4 teacher weights (`llama-perplexity --kl-divergence` for Inkling-2-Mini, exact PyTorch/C++ bit-exact parity for Qwen4-35B-A3B).
2. **Live 5-Prompt Real Answer Evaluation**: Every candidate mobile build is tested via live `/v1/chat/completions` streaming on stock Android (`Samsung Galaxy S24 Ultra`, `11,084 MiB` physical RAM) across French technical explanation, Python binary search, French algebra word problem, 1789 history, and C++ `size_t` unsigned-underflow debugging.
3. **Zero-Swap Telemetry**: Before every run, `am kill-all` is executed, `/proc/meminfo` is logged, and real `majflt` / `VmRSS` / `VmSwap` values are reported transparently — including models like `Prism-Max-K6` (`7.26 GiB`) that exceed the `~6.0 GiB` 12 GB Android cliff.

---

## Building from Source & Testing

```bash
# 1. Build Dual-ISA ARM64 Android engines (libquanta_core.so + libquanta_core_i8mm.so, NDK 28)
./bin/build-quanta-core.sh

# 2. Run host C++20 unit tests (19/19 kernels + BPE code tokenizer parity)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Verify Apple Silicon C-ABI compilation
g++ -std=c++20 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp

# 4. Run Flutter static analysis, widget tests (32/32), and release ARM64 APK build
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --target-platform android-arm64
```
