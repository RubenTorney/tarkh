<p align="center">
  <img src="docs/screenshots/app-icon.png" width="96" alt="Tarkh App Icon" />
</p>

<h1 align="center">Tarkh — Private On-Device Mobile AI & USB-C Compute Engine</h1>

<p align="center">
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Qwen4--35B--A3B--Tarkh--Mobile-0EA5E9?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Inkling--2--Mini--Tarkh--Mobile-FFD21E?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-Wave%207%20ARM64-10B981?style=for-the-badge&logo=android&logoColor=white" alt="Download Android APK"/></a>
  <a href="docs/USB-COMPUTE-SERVER.md"><img src="https://img.shields.io/badge/USB--C%20Server-VS%20Code%20%2B%20OpenCode-06B6D4?style=for-the-badge" alt="USB Compute Server"/></a>
</p>

**Tarkh** is a self-contained mobile LLM runtime (`quanta_core/`) and offline-first Android workspace app (`quanta_app/`) engineered to run frontier sparse MoE models — including **`Qwen4-35B-A3B` (35B MoE + Hybrid Gated DeltaNet + Native MTP)** at **`26.11 tok/s`** decode / **`41.47 tok/s`** prefill and **`Inkling-2-Mini` v3 (26B MoE)** at up to **`33.62 tok/s`** with **128k pure-RAM context** — directly on stock 12 GB smartphones and ARM64 edge devices, plus **1-tap USB-C Compute Server mode** to power VS Code, OpenCode, or Claude Code from your phone with zero cloud calls.

<p align="center">
  <img src="docs/screenshots/tarkh-qwen4-wave7-showcase.png" width="100%" alt="Tarkh Wave 7 Qwen4-35B-A3B & Inkling-2-Mini v3 S24 Ultra Showcase" />
</p>

---

## 🔥 What's New in Wave 7 (`Qwen4-35B-A3B` on Smartphones)

- **ARMv8.6 `i8mm` SMMLA GEMM Engine**: Multi-token prefill throughput on Snapdragon 8 Gen 3 jumped **`2.41×`** from Wave 5 (`17.2 tok/s`) → Wave 6 (`30.8 tok/s`) → **Wave 7 (`41.47 tok/s`)**.
- **Zero-RAM Flash PLE (`TENSOR_READ_LAZY`)**: Streams Qwen4's 160M-row Per-Layer Embedding table directly off UFS 4.0 flash via `pread()` — **`0 MB` RAM**, **`0.05 s`** cold model load!
- **Native 1-Layer MTP Speculative Decoding**: Lossless multi-token prediction boosts Qwen4-35B-A3B decode on Samsung Galaxy S24 Ultra from **`20.06 → 26.11 tok/s` (`+30.2%`)** with zero quality loss.
- **PV-Tuning KL-Divergence Distillation**: Cuts blind 100-chunk KLD by **`-21%` to `-27%`** across all mobile Qwen4 and Inkling-2-Mini v3 quants (`256E-Q2-PV` reaches `PPL 9.7126` — within `+1.4%` of official BF16 `9.5754`!).
- **Automatic 12 GB Android OOM Guard**: `EngineProcess.kt` automatically applies `--no-pack-dense` for Qwen4 on ≤12 GB devices to guarantee **`0` swap** and zero Android LMK kills.

---

## ⚡ Qwen4-35B-A3B Mobile Models (Wave 7 — Live on Hugging Face)

All Qwen4 mobile quants, MTP drafters, and vision projectors live on [**`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF):

| Tier | Model File (Click to Download) | Active RAM | Flash PLE (`0 MB` RAM) | Experts | Blind KLD ↓ | Top-1 ↑ | Blind PPL ↓ | Best For |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ![Fastest 35B](https://img.shields.io/badge/%F0%9F%9F%A2_FASTEST_35B-26.1_tok%2Fs-00C853?style=flat-square) | [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | **4.74 GiB** | 5.36 GiB | 96/256 | 0.8500 | 65.65% | 12.78 | **Peak speed on 8–12 GB phones** (`26.11 tok/s` MTP / `41.47 tok/s` pp, `0` swap) |
| ![12GB Sweet Spot](https://img.shields.io/badge/%F0%9F%94%B5_12GB_%2B_MTP-22--24_tok%2Fs-00B0FF?style=flat-square) | [**`128E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Turbo-Q4Core-Q2-PV.gguf) | **5.80 GiB** | 5.36 GiB | 128/256 | **0.6892** | **68.78%** | **11.25** | **Recommended 12 GB phone + MTP** (beats raw 128E-Q2 in 740 MiB less RAM) |
| ![Balanced 8GB GPU](https://img.shields.io/badge/%F0%9F%94%B7_BALANCED-8GB_GPU_%2F_12GB-2979FF?style=flat-square) | [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) | **6.54 GiB** | 5.36 GiB | 128/256 | **0.6511** | **69.95%** | **10.91** | **12 GB flagship phone & 8 GB GPU** (`168 tok/s` MTP / `4,546 tok/s` pp on GPU) |
| ![Zero-Prune 256E](https://img.shields.io/badge/%F0%9F%9F%A0_MAX_QUALITY-256%2F256_Full-F97316?style=flat-square) | [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | **10.90 GiB** | 10.73 GiB | **256/256** | **0.4720** | **73.84%** | **9.71** | **16 GB+ phones, Mac, 12 GB GPU** (0% expert pruning, `+1.4%` PPL vs BF16!) |
| ![MTP Draft](https://img.shields.io/badge/%E2%9A%A1_NATIVE_MTP-Lossless_Draft-8B5CF6?style=flat-square) | [**`mtp-Qwen4-35B-A3B-Q4_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Q4_0.gguf) / [**`Q8_0`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Q8_0.gguf) | ~430 MiB | — | 1-layer MTP | — | — | — | **100% lossless speculative drafting** (`+30%` mobile decode) |
| ![Vision](https://img.shields.io/badge/%F0%9F%91%81%EF%B8%8F_VISION-mmproj-64748B?style=flat-square) | [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`BF16`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf) | 586 MiB | — | Vision | — | — | — | **Multimodal image understanding** (mobile Q8_0 / desktop BF16) |

### Qwen4-35B-A3B Quality Pareto & Samsung Galaxy S24 Ultra Benchmarks

![Qwen4-35B-A3B Mobile Quantization & Quality Pareto](reports/qwen4-mobile-pareto-unsloth.svg)

![Qwen4-35B-A3B Wave 5 to Wave 7 S24 Ultra & GPU Speed](reports/qwen4-mobile-s24ultra-speed.svg)

---

## ⚡ Inkling-2-Mini v3 Mobile Models (Ultra-Compact 3.2 GiB + 128K Pure RAM)

All Inkling-2-Mini v3 quants and aligned `27.3 MiB` EAGLE-3 draft heads live on [**`RTorney/Inkling-2-Mini-Tarkh-Mobile`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile):

| Tier | Model File (Click to Download) | Size | S24 Ultra Plain | S24 Ultra + EAGLE-3 | 128K Pure (`0` spill) | Blind KLD ↓ | Top-1 ↑ | Best For |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ![Max Speed](https://img.shields.io/badge/%F0%9F%9F%A2_MAX_SPEED-31.9_tok%2Fs-00C853?style=flat-square) | [**`v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) *(+ [`EAGLE-3`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/tarkh-v3-turbo-eagle3.q4_0.bin))* | **3.17 GiB** | **31.93 tok/s** | **25.5 – 32.03 tok/s** | **22.20 tok/s** | 0.597 | 70.9% | **Fastest 8–12 GB phone & 128K context** (`41.9 tok/s` pp) |
| ![Best 12GB](https://img.shields.io/badge/%F0%9F%94%B5_BEST_12GB-33.6_tok%2Fs-00B0FF?style=flat-square) | [**`v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) *(+ [`EAGLE-3`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/tarkh-v3-eagle3-48e.q4_0.bin))* | **3.27 GiB** | **26.35 tok/s** | **22.5 – 33.62 tok/s** | **20.34 tok/s** | **0.483** | **74.1%** | **Daily driver & USB-C OpenCode agent** (best quality under 3.5 GiB) |
| ![Max Quality](https://img.shields.io/badge/%F0%9F%9F%A0_MAX_QUALITY-16GB%2B_%2F_Pi_5-F97316?style=flat-square) | [**`Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **7.26 GiB** | *16 GB+ only* | — | — | **0.098** | **89.6%** | **16 GB phones, Raspberry Pi 5 (16 GB), Desktop** |

> **Rule of thumb:** Pick **`Qwen4-35B-A3B 96E-Turbo` / `128E-Turbo`** when you want **Qwen4's 35B reasoning + vision + native MTP** on a 12 GB flagship, or **`Inkling-2-Mini v3-Mobile / v3-Turbo`** (`3.2 GiB`) for **instant `32–33.6 tok/s`** and **128K RAM-resident context (`4.8 GiB` RAM still free!)** on any 8–12 GB phone.

---

## 🚀 Install & Run on Android (60 Seconds)

1. **Install the Android ARM64 APK**
   - Download the latest ARM64 APK from [**GitHub Releases**](https://github.com/RubenTorney/tarkh/releases/latest) (or build from source below).
2. **Download a Model from Hugging Face**
   - **Qwen4-35B-A3B**: Grab [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) or [**`128E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Turbo-Q4Core-Q2-PV.gguf) + optional [`mtp-Qwen4-35B-A3B-Q4_0.gguf`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Q4_0.gguf).
   - **Inkling-2-Mini v3**: Grab [**`v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) (`3.27 GiB`) + optional [`tarkh-v3-eagle3-48e.q4_0.bin`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/tarkh-v3-eagle3-48e.q4_0.bin) (`27.3 MiB`).
3. **Launch & Auto-Calibrate**
   - Open **Tarkh** → tap **Models** → select your `.gguf` → tap **Auto-Calibrate** (detects your fast CPU cores + Adreno Vulkan GPU automatically) → chat **100% offline**!

---

## 🔌 Use Your Phone as a USB-C Compute Server (30 Seconds)

Plug your phone in via USB-C and use it as a private local LLM server for **VS Code + OpenCode**, **Claude Code**, **Continue.dev**, or **Aider**:

```bash
# 1. On your phone: open Tarkh -> Models -> USB Server (note the phone port)
# 2. On your laptop: open the USB-C tunnel in one command
./bin/tarkh-usb-connect.sh <phone_port>

# 3. Code directly in your terminal with OpenCode powered by your smartphone
opencode run --agent phone -m tarkh-phone/tarkh-mobile "Build a dark HTML5 landing page..."
```

<table>
  <tr>
    <td align="center"><img src="docs/screenshots/07-usb-opencode-live-terminal.png" width="460" alt="Live OpenCode USB-C Terminal Powered by Galaxy S24 Ultra" /><br/><sub><b>Live OpenCode CLI over USB-C (`28.9 t/s` prefill · `14.5 t/s` decode · `0` swap)</b></sub></td>
    <td align="center"><img src="docs/screenshots/08-usb-opencode-web-preview.png" width="460" alt="HTML5 Page Generated Locally on Galaxy S24 Ultra" /><br/><sub><b>Rendered HTML5 Webpage Written 100% Locally on Phone</b></sub></td>
  </tr>
</table>

- **Full setup (copy-paste `opencode.json`, Claude Code LiteLLM bridge, security & teardown)**: [**`docs/USB-COMPUTE-SERVER.md`**](docs/USB-COMPUTE-SERVER.md)

---

## Inside Tarkh

<table>
  <tr>
    <td align="center"><img src="docs/screenshots/tarkh-live-generation.gif" width="195" alt="Live generation speed" /><br/><sub><b>Fastest Live Generation</b> (<a href="docs/screenshots/tarkh-fast-generation.mp4">MP4</a>)</sub></td>
    <td align="center"><img src="docs/screenshots/01-chat-dark-code.png" width="195" alt="Obsidian Dark Mode & Code" /><br/><sub><b>Obsidian Dark & Code Cards</b></sub></td>
    <td align="center"><img src="docs/screenshots/02-chat-light-mode.png" width="195" alt="1-Tap Apple Frost Light Mode" /><br/><sub><b>1-Tap Light Mode</b></sub></td>
    <td align="center"><img src="docs/screenshots/03-web-search-sources.png" width="195" alt="Built-in Web Search" /><br/><sub><b>Zero-Key Web Search</b> (<a href="docs/screenshots/tarkh-web-search-demo.mp4">MP4</a>)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/04-engine-calibration-128k.png" width="195" alt="Device Auto-Calibration" /><br/><sub><b>Auto-Calibration & RAM Telemetry</b></sub></td>
    <td align="center"><img src="docs/screenshots/05-offline-export-pdf-pptx.png" width="195" alt="Offline PDF/PPTX Export" /><br/><sub><b>100% Offline PDF / PPTX / MD Export</b></sub></td>
    <td align="center" colspan="2"><img src="docs/screenshots/06-prefill-decode-benchmark.png" width="195" alt="In-App Prefill & Decode Benchmark" /><br/><sub><b>Live In-App Prefill & Decode Benchmark</b></sub></td>
  </tr>
</table>

---

## Legacy Inkling-2-Mini v1/v2 Analysis & 128K Context Scaling

![KL-Divergence vs GGUF File Size](reports/pareto-kld-vs-size.svg)

![Quality vs Real Decode Speed on Samsung Galaxy S24 Ultra](reports/pareto-quality-vs-speed-s24.svg)

![Context Scaling 2k to 128k on Samsung Galaxy S24 Ultra](reports/context-scaling-s24-ultra.svg)

Full 128K context scaling telemetry (`31.9°C → 34.5°C`, `~5.7 W`), latency breakdown, and commands are documented in [reports/CONTEXT-SCALING-128K.md](reports/CONTEXT-SCALING-128K.md).

---

## Transparent & Reproducible Evaluation Protocol

1. **Quality & Faithfulness (Blind 100-Chunk KLD, Top-1 / Top-5 Match, Blind PPL)**
   - Evaluated against official `BF16` (`Qwen/Qwen4-35B-A3B`, `PPL = 9.5754`) and `BF16/NVFP4` (`thinkingmachines/Inkling-2-Mini`) teacher weights on blind held-out evaluation chunks:
     ```bash
     llama-perplexity -m <model.gguf> -f corpus-eval.txt \
       --kl-divergence --kl-divergence-base <teacher-logits.bin> \
       --chunks 100 -c 512 -ngl 99 -fa on
     ```
   - All Qwen4 mobile scores include **exact on-disk quantized PLE lookup** (`0.00036` memory-to-disk gap).

2. **Mobile Speed & RAM Profiling (Samsung Galaxy S24 Ultra, Stock Android, 12 GB LPDDR5X)**
   - Measured clean-RAM steady-state (`majflt = 0`, `0` swap, `--threads 6`, Cortex-X4 + A720 affinity) with native ARMv8.6 `i8mm` SMMLA + Adreno 750 UMA hybrid prefill.

---

## Key Features & Multi-Platform Support

- **Minimalist Apple / ChatGPT-Style UI**: Obsidian Dark & Apple Frost Light themes with **1-tap Sun/Moon toggle**, collapsible reasoning blocks, and clean code cards.
- **100% Offline Private Workspace**: Attach **PDF, `.docx`, `.pptx`, Images, CSV, Markdown, or Source Code** on-device, and export answers to **A4 PDF, 16:9 PPTX, Markdown, or Source Code**.
- **Opt-In Zero-API-Key Web Search**: 1-tap **Web** toggle with collapsible cited source cards (`[1]`, `[2]`, …).
- **USB-C Compute Server**: Serve OpenCode, Claude Code, Continue.dev, and Aider over USB-C ([docs/USB-COMPUTE-SERVER.md](docs/USB-COMPUTE-SERVER.md)).
- **Multi-Platform ARM64**: **Android ARM64**, native **Raspberry Pi 5 / Linux ARM64** ([docs/RASPBERRY-PI.md](docs/RASPBERRY-PI.md)), and experimental **iOS** ([docs/IOS-EXPERIMENTAL.md](docs/IOS-EXPERIMENTAL.md)).

---

## Building from Source & Testing

```bash
# 1. Build ARM64 Android engine (Android NDK 28)
./bin/build-quanta-core.sh

# 2. Run host C++ unit tests
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Run Flutter & Node test suites
cd quanta_app && flutter analyze && flutter test && cd .. && npm test

# 4. Build release ARM64 Android APK
cd quanta_app && flutter build apk --release --target-platform android-arm64
```
