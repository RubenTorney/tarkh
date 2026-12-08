<p align="center">
  <img src="docs/screenshots/app-icon.png" width="88" alt="Tarkh Monochrome App Icon" />
</p>

<h1 align="center">Tarkh — Private On-Device Mobile AI &amp; 3-Mode Compute Engine</h1>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20Dual--ISA%20ARM64-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v1.3.0 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
  <a href="docs/USB-COMPUTE-SERVER.md"><img src="https://img.shields.io/badge/Bridge-USB--C%20%C2%B7%20Wi--Fi%20%C2%B7%20BT-52525B?style=for-the-badge" alt="3-Mode Compute Server"/></a>
</p>

**Tarkh `v1.3.0`** is a self-contained mobile LLM runtime (`quanta_core/`, `2.2 MiB` zero-dependency C++20 Dual-ISA ARM64 engine) and Swiss-monochrome offline-first Android workspace app (`quanta_app/`) supporting **three native mobile MoE architectures** directly on 6–16 GB smartphones — with **Vulkan KGSL non-swappable UMA RAM locking (`0.0 MiB` swap)**, **3-mode laptop compute bridging (`USB-C · Wi-Fi LAN + mDNS · Bluetooth RFCOMM`)**, **zero cloud calls, and zero API keys**:

1. **`Qwen4-35B-A3B`** — **NEW 0%-pruned `256E-Unpruned-v2` (`8.9 / 10`)** running live on a stock **12 GB Galaxy S24 Ultra** (`6.06 GiB` Vulkan KGSL lock + UFS 4.0 LRU) + compact **`246 MiB` Dec-7 `Q40Core-SymQ2` MTP drafter** (**`10.91 tok/s`** Python · **`15.08 tok/s`** Code Edit `2.21×`, `100%` bit-exact), alongside `96E-Turbo` (**`58.0 tok/s`** prefill, **`30.7 tok/s`** Suffix-32, **`0.06 s`** cold boot).
2. **`MiniCPM5-15B-A2.5B`** — **NEW 0%-pruned `160E-Hybrid8L-1KChat-v13PV` (`5.74 GiB`, `-31.0%` KLD, `8.8 / 10`)** 100% locked in non-swappable Vulkan KGSL RAM (**`24.13 tok/s`** short · **`15.69 tok/s` at `16K`** `3.23×` · **`12.84 tok/s` at `32K`** with MSA-2 + `K8V4`).
3. **`Inkling-2-Mini`** — Ultra-compact `3.17–3.27 GiB` looped MoE with **RAM-resident `Q4_0` KV up to `128K` context (`0 MiB` disk spill)** (**`28.5 tok/s`** `B=1`, **`19.3 tok/s` at `128K`**) + **NEW opt-in 1-pass LoRA Self-Speculative packs (`89.5%–92.6%` exact acceptance)** converted from [`@tarat_211`](https://huggingface.co/tarat122/inkling-selfspec-p1-draft).

<p align="center">
  <img src="reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Tarkh v1.3.0 Release Highlights — Unpruned 35B, Vulkan KGSL Lock, SymQ2 MTP, and 3-Mode Wireless Bridge" />
</p>

---

## What’s New in `v1.3.0`

- **Vulkan KGSL Non-Swappable UMA RAM Lock (`--vk-lock`)**: Allocates the hot model slab (`4.5–6.06 GiB`) in `DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED` GPU driver memory on unrooted Android — cutting `RssAnon` by ~95%, keeping **`VmSwap = 0.0 MiB`**, and boosting multi-turn throughput **`+31.5%` to `+53.4%`** with **`2.8×–4.5×` faster TTFT**.
- **3-Mode Laptop Compute Bridge (`USB-C · Wi-Fi LAN + mDNS · Bluetooth RFCOMM`)**: Free up your USB-C port to fast-charge your phone while coding in **OpenCode / VS Code / Claude Code / Cline**! Zero-reload live Wi-Fi LAN relay (strictly RFC1918 private LAN + `_tarkh._tcp.` mDNS discovery) and multiplexed Bluetooth SPP/RFCOMM (`TKBT` v1 framed streams) paired with a zero-dependency stdlib client ([`bin/tarkh-bridge.py`](bin/tarkh-bridge.py)).
- **0%-Pruned Flagships on 12 GB Android**:
  - **`Qwen4-35B 256E-Unpruned-v2`** (`15.42 GiB` disk / `6.06 GiB` Vulkan lock, **`8.9 / 10`**) + **`246 MiB` Dec-7 `SymQ2` MTP** (`-218.5 MiB` RAM vs `Q4K`, **`10.91 t/s`** Python / **`15.08 t/s`** Code Edit on S24 Ultra).
  - **`MiniCPM5-15B 160E-Hybrid8L-v13PV`** (`5.74 GiB` 100% Vulkan-locked, **`-31.0%` KLD**, **`8.8 / 10`**, **`15.69 t/s @ 16K`** via MSA-2 + `K8V4`).
- **Native 1-Pass LoRA Self-Speculative Engine for `Inkling-2-Mini`** (`--self-spec-lora`): Zero-duplication 1-pass LoRA drafting + bit-exact SWA KV ring rollback + Lookup-First (`89.5%–92.6%` exact acceptance on 16T CPU, `83.5%` on S24 Ultra; credit [`@tarat_211`](https://huggingface.co/spaces/tarat122/inkling-selfspec)).
- **Native OpenAI `tools` + `tool_calls` & Zero-Copy Drop Folder**: Full agentic tool-calling across Hermes/Qwen JSON, Qwen4 XML, and MiniCPM5 XML+CDATA; drop multi-GB `.gguf` files straight into `/Android/media/dev.quanta.quanta_app/models/` with zero storage permissions or duplication.
- **Full-Text Chat Search, Bulk Purge & 1-Tap RAM Purge**: Search across every message body, multi-select/swipe delete, and 1-tap background RAM purge + Airplane shortcut inside Engine Settings.
- **Verified Quality Gates**: **`28/28` C++20 `test_kernels`**, **`36/36` Flutter `widget_test`**, **`flutter analyze` 0 issues**, **`TKBT` 4× concurrent SSE self-test PASS**, and Apple Silicon `macos-15` CI GREEN.

---

## `v1.2.0 → v1.3.0` Progression & Competitive Positioning (Galaxy S24 Ultra, 12 GB RAM)

<p align="center">
  <img src="reports/v13/tarkh_v13_progression_before_after.svg" width="100%" alt="Tarkh v1.2.0 to v1.3.0 Progression — Quality, Long-Context Speed, and Vulkan Zero-Swap Lock" />
</p>

<p align="center">
  <img src="reports/v13/tarkh_v13_vs_competitors.svg" width="100%" alt="Tarkh v1.3.0 Mobile Efficiency vs Local Competitors" />
</p>

---

## Model Lineup (100% Aligned with Hugging Face)

### 1. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B Hybrid MoE + Gated DeltaNet + Flash-Streamed PLE (`0 MiB` RAM for the 160M-row n-gram table) + Native Dec-7 MTP / DFlash2 / Vision:

| Model / Companion (Live on HF) | Disk / Active RAM | Pruning | Quality (`Live` / `Blind PPL`) | S24 Ultra Live Speed (`quanta_core v1.3.0`) | Target Device |
|---|---:|---:|---:|---:|---|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) *(New `v1.3.0`)* | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%` (`256E`)** | **`8.9 / 10`** *(0% pruned)* | **`10.91`** Python (`+SymQ2 MTP`) · **`15.08`** Edit (`+lookup`, `2.21×`) · `0` swap | **12–16 GB Phones — Zero-Pruning Flagship 35B** |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) *(New `v1.3.0`)* | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN PPL 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** · `39.4` `pp256` | **12 GB Phones — Fast Balanced 35B + `64K`** |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`28.8`** HTTP+DF2 · **`30.7`** Suf32 · **`58.0`** `pp256` | **12 GB Phones (Fastest 35B, `0.06 s` boot)** |
| [**`128E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Turbo-Q4Core-Q2-PV.gguf) | `11.16` / **`5.80 GiB`** | `50.0%` (`128E`) | `11.25` / `0.689` | Fits 12–16 GB (`--vk-lock`) | **12–16 GB Phones** |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) | `11.92` / **`6.54 GiB`** | `50.0%` (`128E`) | `10.91` / `0.651` | `132.6` (`168.0` MTP) · `4,546` `pp2048` on RTX 3090 | **8 GB GPUs, 16 GB Phones & Macs** |
| [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `21.63` / **`10.90 GiB`** | **`0%` (`256E`)** | **`9.71`** / **`0.472`** | Fits 12–16 GB GPU / Mac | **Zero-Pruning Desktop / Apple Silicon** |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) *(New `v1.3.0`)* | **`245.7 MiB`** | — | **100% bit-exact** | **`10.91`** Python · **`15.08`** Edit (`+10.8%` vs Q4K, `-218 MiB` RAM) | **Recommended Mobile MTP Drafter** |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) / [**`Q40All`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) *(New `v1.3.0`)* | `464` / `462 MiB` | — | **100% bit-exact** | `1.92×` CPU · `48.2%` accept (`k=4`) | 16 GB+ Phones & Desktop CPU |
| [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `212 MiB` | — | **100% bit-exact** | **`2.02×` HTTP speedup** (`0.00 s` load) | Pre-packed `Q4PACK4R` DFlash2 |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`BF16`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf) | `586` / `861 MiB` | — | Vision | 1-tap Vision toggle in Tarkh App | On-device image understanding |
| [**`mtp-Qwen4-35B-A3B-Q4_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Q4_0.gguf) / [**`Q8_0`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Q8_0.gguf) | `1.12` / `1.87 GiB` | — | **100% bit-exact** | **`168.0 tok/s`** on RTX 3090 | Desktop `llama.cpp` MTP drafter |

---

### 2. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

Built natively into `quanta_core/minicpm5.hpp` (4-row NEON SDOT / `i8mm` dense core + Hybrid-8L slab + T-MAC `Q2_0_SYM` experts + MSA-2 Sparse Attention + `K8V4` KV):

| Model / Companion (Live on HF) | Size / Active RAM | Pruning / `K` | Blind KLD | S24 Ultra Short / `16K` / `32K` (`0` swap) | Live 5-Prompt Quality | Target Device |
|---|---:|---:|---:|---:|---:|---|
| [**`MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) *(New `v1.3.0`)* | **`5.74 GiB`** *(`5.88 GiB` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31.0%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **12 GB Flagships — Best Coding, Math & `32K` Quality** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** *(C++ Debug `9.5/10`)* | **12 GB Phones — Peak Raw Speed & Lower RAM** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) *(New `v1.3.0`)* | `32.5 MiB` | — | Lookahead | 2-layer expert prefetcher | Lossless | Optional streaming prefetcher |

---

### 3. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

Compact looped MoE with **RAM-resident `Q4_0` KV up to `128K` context (`0 MiB` disk spill)**, paired `27.3 MiB` EAGLE-3 + Hot-16k heads, and **NEW opt-in 1-pass LoRA Self-Speculative packs**:

| Model / Companion (Live on HF) | Size | Pruning / `K` | Blind 100ch KLD / Top-1 | S24 Ultra `4K` (`B=1` / `EAGLE-3` / `pp256`) | S24 Ultra `128K` (`0` spill) | Target Device |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) *(+ [`turbo-eagle3`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/tarkh-v3-turbo-eagle3.q4_0.bin))* | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / `22.8` / **`36.1 tok/s`** | **`19.3 tok/s`** *(`5.18 GiB` free)* | **6–12 GB Phones (Max Speed & `128K`)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) *(+ [`48e-eagle3`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/tarkh-v3-eagle3-48e.q4_0.bin))* | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / `20.2` / **`37.1 tok/s`** | **`16.2 tok/s`** *(`4.97 GiB` free)* | **8–12 GB Phones (Best Compact Quality)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | `61.7 tok/s` / `1,207 pp` on RTX 3090 | *16 GB+ only* | **16 GB+ Phones, Pi 5 (16 GB), Desktop GPU** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) *(New `v1.3.0`)* | `31.3` / `16.6 MiB` | — | **100% lossless** (`@tarat_211`) | **`89.5%–92.6%`** acc CPU · **`83.5%`** S24U | Bit-exact SWA KV rollback | Opt-in `--self-spec-lora` (GPU / Hot-Head) |

---

## Long-Context Scaling (`MSA-2` · `QSA` · `128K` Q4 KV)

<p align="center">
  <img src="reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Tarkh v1.3.0 MSA-2 and QSA Long-Context Scaling on Samsung Galaxy S24 Ultra" />
</p>

---

## 3-Mode Compute Bridge (`USB-C · Wi-Fi LAN · Bluetooth RFCOMM`)

Turn your phone into a dedicated private OpenAI-compatible AI server for **OpenCode, VS Code, Claude Code, Cline, or Aider** — over **USB-C**, **local Wi-Fi LAN (+ mDNS `_tarkh._tcp.`)**, or **Bluetooth RFCOMM (`TKBT` v1)** so you can unplug USB-C anytime to fast-charge your phone!

<p align="center">
  <img src="reports/v13/tarkh_v13_wireless_compute_bridge.svg" width="100%" alt="Tarkh v1.3.0 3-Mode Wireless Compute Bridge — USB-C, Wi-Fi LAN, and Bluetooth RFCOMM" />
</p>

- **Full Setup Guide (USB-C · Wi-Fi LAN · Bluetooth + `bin/tarkh-bridge.py`)**: [docs/USB-COMPUTE-SERVER.md](docs/USB-COMPUTE-SERVER.md)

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

1. **Install the Android APK**: Download `tarkh-v1.3.0-android-arm64.apk` from [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (Dual-ISA `i8mm` + baseline ARM64 auto-dispatch).
2. **Zero-Copy Drop Folder or Import**: Drop `.gguf` (+ optional `mtp-*.gguf` / `.pack` / `mmproj-*.gguf`) into `/Android/media/dev.quanta.quanta_app/models/` and tap **Rescan** — or import directly in **Tarkh → Models**.
3. **Auto-Calibrate & Chat / Bridge**: Tap **Auto-Calibrate**, keep **Vulkan KGSL Lock** on `Auto`, and chat **100% offline** — or open **Compute Server** to connect **OpenCode / VS Code / Claude Code** over **USB-C, Wi-Fi LAN, or Bluetooth**.

- **Full App User & Troubleshooting Guide**: [docs/APP-GUIDE.md](docs/APP-GUIDE.md)
- **3-Mode Compute Server (USB-C / Wi-Fi / Bluetooth)**: [docs/USB-COMPUTE-SERVER.md](docs/USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64**: [docs/RASPBERRY-PI.md](docs/RASPBERRY-PI.md)
- **Apple Silicon (iOS / iPadOS / macOS C-ABI)**: [docs/IOS-EXPERIMENTAL.md](docs/IOS-EXPERIMENTAL.md)

---

## Building from Source & Verification Gates

```bash
# 1. Build Dual-ISA ARM64 Android engines (libquanta_core.so + libquanta_core_i8mm.so, NDK 28)
./bin/build-quanta-core.sh

# 2. Run host C++20 unit tests (28/28 kernels + BPE code tokenizer + Inkling self-spec SWA KV rollback)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Verify Apple Silicon C-ABI compilation & Bluetooth/Wi-Fi TKBT bridge self-test
g++ -std=c++20 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test

# 4. Run Flutter static analysis, widget tests (36/36), and release ARM64 APK build
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --target-platform android-arm64
```
