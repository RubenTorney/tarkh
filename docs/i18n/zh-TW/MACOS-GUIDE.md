# Tarkh macOS 使用指南（Apple Silicon M1-M4 與舊款 Intel x86_64 Mac，8 GB / 16 GB+）

**語言（16 種）：** [English](../../MACOS-GUIDE.md) | [Français](../fr/MACOS-GUIDE.md) | [Español](../es/MACOS-GUIDE.md) | [Deutsch](../de/MACOS-GUIDE.md) | [Italiano](../it/MACOS-GUIDE.md) | [Português](../pt/MACOS-GUIDE.md) | [Русский](../ru/MACOS-GUIDE.md) | [简体中文](../zh-CN/MACOS-GUIDE.md) | **繁體中文** | [日本語](../ja/MACOS-GUIDE.md) | [한국어](../ko/MACOS-GUIDE.md) | [العربية](../ar/MACOS-GUIDE.md) | [हिन्दी](../hi/MACOS-GUIDE.md) | [Bahasa Indonesia](../id/MACOS-GUIDE.md) | [ไทย](../th/MACOS-GUIDE.md) | [Tiếng Việt](../vi/MACOS-GUIDE.md)

> **macOS 社群測試版（分支 `feat/macos-intel-universal`，預發布 `v2.4.1-macos-beta.1`）**
> 在 **Apple Silicon (M1-M4)**、**2013-2020 舊款 Intel Mac（8 GB / 16 GB+）** 與 **2013 年前老款 Intel Mac** 上 100% 離線執行零裁剪 15B 至 35B Tarkh `.tarkh` MoE 模型。無需 Python、無需 Docker、無需雲端金鑰，**Tarkh Desktop** 與 **Tarkh.app** 皆內建**全部 16 種介面語言**。

- **下載 macOS 測試版執行檔：** [GitHub Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **回報測試與效能數據：** [硬體基準測試 Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [問題與建議](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. macOS 實際介面截圖

macOS 版 Tarkh 與 Linux、Windows、Android 及 Raspberry Pi 5 採用完全相同的瑞士單色設計、即時診斷儀表板、一鍵模型庫、IDE 閘道、區網 Wi-Fi 分享與 16 種語言切換。

### 淺色工作區（Paper Light）與即時診斷儀表板（macOS）
![macOS 版 Tarkh Desktop - 工作區與即時診斷儀表板](../../assets/screenshots/macos-desktop-cockpit.png)

### 本機 `quanta_core` 引擎、安全記憶體上限與 Eco / Balanced / Max 模式
![macOS 版 Tarkh Desktop - 本機 quanta_core 引擎](../../assets/screenshots/macos-desktop-engine.png)

### 一鍵模型庫（Tarkh v2 旗艦模型）
![macOS 版 Tarkh Desktop - 一鍵模型庫](../../assets/screenshots/macos-desktop-gallery.png)

### IDE 閘道與家庭 Wi-Fi 區網伺服器（LAN）
![macOS 版 Tarkh Desktop - IDE 閘道與 LAN 分享](../../assets/screenshots/macos-desktop-ide-lan.png)

### 深色 Obsidian 模式與即時 16 語言切換
![macOS 版 Tarkh Desktop - 深色模式](../../assets/screenshots/macos-desktop-dark.png)
![macOS 版 Tarkh Desktop - 多語言切換](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. Mac 機型與對應版本

| Mac 世代 | CPU 架構與指令集 | 最低 macOS | 建議執行檔 |
|---|---|---|---|
| **Apple Silicon（2020-2026：M1 / M2 / M3 / M4）** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64`（或 Universal） |
| **舊款 Intel Mac（2013-2020：Haswell 至 Comet Lake）** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64`（或 Universal） |
| **2013 年前 Intel Mac（2011-2012：Sandy/Ivy Bridge）** | `x86_64` (SSE4.2，無 AVX2/FMA) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **通用 Mac 套件（Intel 2013+ 與 Apple Silicon）** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

---

## 3. 依 Mac 記憶體推薦的模型（8 GB / 16 GB / 24+ GB）

| Mac 記憶體 | 日常主力模型 | 更大規模 MoE 模型 | 備註 |
|---|---|---|---|
| **8 GB Mac**（Intel 或 M1/M2） | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) 或 **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`，自動 Hot-Expert 池) | 建議將上下文設於 8K-32K。 |
| **16 GB Mac**（舊款 Intel MacBook Pro / iMac / Mac mini 或 Apple Silicon） | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`，全量常駐 RAM) 與 **`Inkling-2-Mini`** (`6.63 GiB`，全量常駐 RAM) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + `pread` PLE，自動 Hot-Expert 池) | 透過 `F_NOCACHE` 與 `vm_statistics64` 避免 swap 抖動。 |
| **24 GB - 64+ GB Mac** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | 三大旗艦模型皆可全量駐留 RAM | 支援最高 `128K` / `256K` 上下文（`BinKV-Q4`）。 |

---

## 4. 快速安裝（兩種方式）

### 方式 A：單行自動安裝（`tarkh-desktop` + `quanta_core`，推薦）

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

啟動 Tarkh Desktop：

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### 方式 B：原生 Universal 應用程式（`Tarkh.app`）

1. 從 [Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1) 下載 **`Tarkh-macOS-universal.app.zip`**。
2. 解壓縮並移至 `/Applications/`。
3. 首次開啟前於終端機移除 Gatekeeper 隔離屬性（社群測試版尚未付費公證）：

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

---

## 5. 將舊款 16 GB Mac 變成靜音家庭 Wi-Fi AI 伺服器

```bash
tarkh --lan --no-open
```

自動啟用 Bearer 權杖驗證，讓區網內的手機、筆電與程式代理（OpenCode、Claude Code、Cline、Roo）直接連線使用。

---

## 6. 於 macOS 從原始碼編譯

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac (2013-2020 AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# 2013 年前舊款 Intel Mac (SSE4.2, 無 AVX2, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. 歡迎協助測試與回報

執行 `quanta_core --doctor` 並在 GitHub Issues 分享你的 Mac 機型、macOS 版本、執行檔與 `pp` / `tg` (`tok/s`) 數據。

作者：Ruben Torney ([rubentorney.com](https://rubentorney.com))
