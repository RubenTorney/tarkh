# Tarkh for macOS Guide (Apple Silicon M1-M4 & Older Intel x86_64 Macs, 8 GB / 16 GB+)

**Languages (16):** **English** | [Français](i18n/fr/MACOS-GUIDE.md) | [Español](i18n/es/MACOS-GUIDE.md) | [Deutsch](i18n/de/MACOS-GUIDE.md) | [Italiano](i18n/it/MACOS-GUIDE.md) | [Português](i18n/pt/MACOS-GUIDE.md) | [Русский](i18n/ru/MACOS-GUIDE.md) | [简体中文](i18n/zh-CN/MACOS-GUIDE.md) | [繁體中文](i18n/zh-TW/MACOS-GUIDE.md) | [日本語](i18n/ja/MACOS-GUIDE.md) | [한국어](i18n/ko/MACOS-GUIDE.md) | [العربية](i18n/ar/MACOS-GUIDE.md) | [हिन्दी](i18n/hi/MACOS-GUIDE.md) | [Bahasa Indonesia](i18n/id/MACOS-GUIDE.md) | [ไทย](i18n/th/MACOS-GUIDE.md) | [Tiếng Việt](i18n/vi/MACOS-GUIDE.md)

> **macOS Community Beta (`v2.4.1-macos-beta.1` on branch `feat/macos-intel-universal`)**
> Run 0%-pruned 15B to 35B Tarkh `.tarkh` MoE models 100% offline on **Apple Silicon (M1-M4)**, **older 2013-2020 Intel Macs (8 GB / 16 GB+)**, and **pre-2013 legacy Intel Macs**. Zero Python, zero Docker, zero cloud API keys, and **all 16 interface languages** built into both **Tarkh Desktop** and **Tarkh.app**.

- **Download macOS Beta Binaries:** [GitHub Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **Share Benchmarks & Test Feedback:** [Hardware Benchmark Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [Bug Report / Feedback](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. Real macOS Interface Screenshots

Tarkh on macOS offers the exact same Swiss-monochrome experience, Live Diagnostic Cockpit, 1-Click Model Gallery, IDE Gateway, LAN Wi-Fi Server, and 16-language UI as Linux, Windows, Android, and Raspberry Pi 5.

### Paper Light Workspace & Live Diagnostic Cockpit (macOS)
![Tarkh Desktop on macOS - Workspace and Live Diagnostic Cockpit](assets/screenshots/macos-desktop-cockpit.png)

### Local `quanta_core` Engine, Safe Memory Limit & Eco / Balanced / Max Profiles
![Tarkh Desktop on macOS - Local quanta_core Engine and Safe Memory Limit](assets/screenshots/macos-desktop-engine.png)

### 1-Click Model Gallery (Tarkh v2 Champions)
![Tarkh Desktop on macOS - 1-Click Model Gallery](assets/screenshots/macos-desktop-gallery.png)

### IDE Gateway & Home Wi-Fi LAN Sharing
![Tarkh Desktop on macOS - IDE Gateway and LAN Wi-Fi Sharing](assets/screenshots/macos-desktop-ide-lan.png)

### Obsidian Dark Mode & Live 16-Language Switcher (Example: Français)
![Tarkh Desktop on macOS - Obsidian Dark Mode](assets/screenshots/macos-desktop-dark.png)
![Tarkh Desktop on macOS - Live French Interface](assets/screenshots/macos-desktop-fr.png)

---

## 2. Which Mac & Which Binary?

| Mac Generation | CPU Architecture & ISA | Min macOS | Recommended Binary |
|---|---|---|---|
| **Apple Silicon (2020-2026: M1 / M2 / M3 / M4)** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64` (or Universal) |
| **Older Intel Macs (2013-2020: Haswell to Comet Lake)** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64` (or Universal) |
| **Legacy Pre-2013 Intel Macs (2011-2012: Sandy/Ivy Bridge)** | `x86_64` (SSE4.2, zero AVX2/FMA) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **Universal Mac Bundle (Intel 2013+ & Apple Silicon)** | `arm64` + `x86_64` fat Mach-O | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

> **Automatic hardware detection:** If you use the 1-line installer below, it automatically detects Apple Silicon (even inside a Rosetta 2 terminal), 2013-2020 Intel AVX2 Macs, and pre-2013 non-AVX2 Intel Macs, verifies SHA-256 checksums, and clears macOS Gatekeeper quarantine automatically.

---

## 3. Recommended Models by Mac RAM (8 GB / 16 GB / 24+ GB)

All three flagship Tarkh v2 MoE models run 100% locally with automatic **`TARKH-MFlashKV-Edge v2`** (`APFS` 4 KiB-aligned unlinked spill) and automatic **Quanta Hot-Expert RAM Pool** (`F_NOCACHE` cold bypass):

| Mac RAM | Best All-Around Model | Larger Frontier MoE Fit | Notes |
|---|---|---|---|
| **8 GB Mac** (Intel or M1/M2) | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) or **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`, auto Hot-Expert Pool) | Keep context at 8K-32K for crisp responsiveness. |
| **16 GB Mac** (Older Intel MacBook Pro / iMac / Mac mini or Apple Silicon) | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`, 100% in RAM) & **`Inkling-2-Mini`** (`6.63 GiB`, 100% in RAM) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + `pread` PLE, auto Hot-Expert RAM Pool) | Zero swap thrashing thanks to `F_NOCACHE` cold bypass and macOS `vm_statistics64` memory guard. |
| **24 GB - 64+ GB Mac** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | All 3 champions 100% resident in RAM | Up to `128K` / `256K` context with `BinKV-Q4`. |

---

## 4. Quick Install (2 Options)

### Option A: 1-Line Installer (`tarkh-desktop` + `quanta_core`, Recommended)

Works on **Apple Silicon**, **2013-2020 Intel Macs (AVX2)**, and **pre-2013 Legacy Intel Macs (SSE4.2)**:

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

Optional dry-run to inspect your Mac first (CPU, AVX2, cores, RAM, recommended model):

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash -s -- --check
```

Then launch Tarkh Desktop:

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### Option B: Universal Native macOS App (`Tarkh.app`)

1. Download **`Tarkh-macOS-universal.app.zip`** from the [v2.4.1-macos-beta.1 Pre-Release](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1).
2. Unzip and move **`Tarkh.app`** into `/Applications/`.
3. Because this community beta is not notarized with a paid Apple Developer certificate yet, clear the macOS Gatekeeper quarantine flag once in Terminal:

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

4. Inside the app, open **Settings -> Language** to pick any of the **16 supported languages**, and open **Models -> Tarkh v2 Champions** to install a 1-click bundle.

---

## 5. Turn an Older 16 GB Mac into a Silent Home Wi-Fi AI Server

You can place an older 16 GB MacBook Pro, Mac mini, or iMac on your home network and serve Tarkh to your phones, tablets, laptops, and coding agents (OpenCode, Claude Code, Cline, Roo) over local Wi-Fi with automatic Bearer token security:

```bash
# Headless LAN server + UI + OpenAI-compatible gateway on port 4173:
tarkh --lan --no-open
```

- Open the printed LAN URL + Bearer token from any device on your Wi-Fi.
- Select **Eco** profile in Tarkh Desktop (or `--power-mode eco`) to keep fans quiet and temperatures cool during long sessions.

---

## 6. Build From Source on macOS

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac (2013-2020 Haswell-Comet Lake, AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Older pre-2013 Intel Mac (SSE4.2, zero AVX2/FMA, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Pure-Rust zero-crate Tarkh Desktop:
cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. Help Us Test (Community Feedback Wanted)

Please run the 2-second hardware check and share your results (especially on **older 16 GB Intel Macs** and **macOS 11/12/13**):

```bash
quanta_core --doctor
```

When opening an issue or replying with feedback, include:
1. Mac model & year (e.g. `MacBookPro15,1`, 2018 Intel i7 16 GB, or Mac mini M2 16 GB)
2. macOS version (`sw_vers -productVersion`)
3. Binary tested (`install-macos.sh` / `Tarkh.app` / `x86_64` / `x86_64-legacy` / `arm64`)
4. Model tested + observed `pp` / `tg` (`tok/s`) and RAM behavior

Author: Ruben Torney ([rubentorney.com](https://rubentorney.com))
