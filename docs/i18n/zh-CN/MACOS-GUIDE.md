# Tarkh macOS 使用指南（Apple Silicon M1-M4 与老款 Intel x86_64 Mac，8 GB / 16 GB+）

**语言（16 种）：** [English](../../MACOS-GUIDE.md) | [Français](../fr/MACOS-GUIDE.md) | [Español](../es/MACOS-GUIDE.md) | [Deutsch](../de/MACOS-GUIDE.md) | [Italiano](../it/MACOS-GUIDE.md) | [Português](../pt/MACOS-GUIDE.md) | [Русский](../ru/MACOS-GUIDE.md) | **简体中文** | [繁體中文](../zh-TW/MACOS-GUIDE.md) | [日本語](../ja/MACOS-GUIDE.md) | [한국어](../ko/MACOS-GUIDE.md) | [العربية](../ar/MACOS-GUIDE.md) | [हिन्दी](../hi/MACOS-GUIDE.md) | [Bahasa Indonesia](../id/MACOS-GUIDE.md) | [ไทย](../th/MACOS-GUIDE.md) | [Tiếng Việt](../vi/MACOS-GUIDE.md)

> **macOS 社区测试版（分支 `feat/macos-intel-universal`，预发布 `v2.4.1-macos-beta.1`）**
> 在 **Apple Silicon (M1-M4)**、**2013-2020 款老 Intel Mac（8 GB / 16 GB+）** 以及 **2013 年前老款 Intel Mac** 上 100% 离线运行零裁剪 15B 至 35B Tarkh `.tarkh` MoE 模型。无需 Python、无需 Docker、无需云端 API 密钥，**Tarkh Desktop** 与 **Tarkh.app** 均内置**全部 16 种界面语言**。

- **下载 macOS 测试版二进制文件：** [GitHub Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **提交测试反馈与基准成绩：** [硬件基准测试 Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [问题反馈](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. macOS 真实界面截图

macOS 版 Tarkh 提供与 Linux、Windows、Android 和树莓派 5 完全一致的瑞士单色界面、实时诊断驾驶舱、一键模型库、IDE 网关、局域网 Wi-Fi 共享以及 16 种语言切换。

### 浅色工作区（Paper Light）与实时诊断驾驶舱（macOS）
![macOS 版 Tarkh Desktop - 工作区与实时诊断驾驶舱](../../assets/screenshots/macos-desktop-cockpit.png)

### 本地 `quanta_core` 引擎、安全内存上限与 Eco / Balanced / Max 功耗模式
![macOS 版 Tarkh Desktop - 本地 quanta_core 引擎](../../assets/screenshots/macos-desktop-engine.png)

### 一键模型库（Tarkh v2 旗舰模型）
![macOS 版 Tarkh Desktop - 一键模型库](../../assets/screenshots/macos-desktop-gallery.png)

### IDE 网关与家庭 Wi-Fi 局域网共享（LAN）
![macOS 版 Tarkh Desktop - IDE 网关与 LAN 共享](../../assets/screenshots/macos-desktop-ide-lan.png)

### 深色 Obsidian 模式与实时 16 语言切换
![macOS 版 Tarkh Desktop - 深色模式](../../assets/screenshots/macos-desktop-dark.png)
![macOS 版 Tarkh Desktop - 多语言界面切换](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. 不同 Mac 对应的版本选择

| Mac 机型代际 | CPU 架构与指令集 | 最低 macOS | 推荐二进制文件 |
|---|---|---|---|
| **Apple Silicon（2020-2026：M1 / M2 / M3 / M4）** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64`（或 Universal） |
| **老款 Intel Mac（2013-2020：Haswell 至 Comet Lake）** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64`（或 Universal） |
| **2013 年前老款 Intel Mac（2011-2012：Sandy/Ivy Bridge）** | `x86_64` (SSE4.2，无 AVX2/FMA) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **通用 Mac 融合包（Intel 2013+ 与 Apple Silicon）** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

---

## 3. 按 Mac 内存推荐的模型（8 GB / 16 GB / 24+ GB）

| Mac 内存 | 日常主力推荐 | 更大规模 MoE 模型 | 说明 |
|---|---|---|---|
| **8 GB Mac**（Intel 或 M1/M2） | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) 或 **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`，自动 Hot-Expert 池) | 建议上下文保持在 8K-32K。 |
| **16 GB Mac**（老款 Intel MacBook Pro / iMac / Mac mini 或 Apple Silicon） | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`，全量驻留内存) 与 **`Inkling-2-Mini`** (`6.63 GiB`，全量驻留内存) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + `pread` PLE，自动 Hot-Expert 内存池) | 通过 `F_NOCACHE` 冷旁路与 `vm_statistics64` 避免 macOS 交换抖动。 |
| **24 GB - 64+ GB Mac** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | 三大旗舰模型全部全量常驻内存 | 支持高达 `128K` / `256K` 上下文（`BinKV-Q4`）。 |

---

## 4. 快速安装（两种方式）

### 方式 A：一行命令自动安装（`tarkh-desktop` + `quanta_core`，推荐）

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

启动 Tarkh Desktop：

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### 方式 B：原生 Universal 应用（`Tarkh.app`）

1. 从 [Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1) 下载 **`Tarkh-macOS-universal.app.zip`**。
2. 解压并将 **`Tarkh.app`** 拖入 `/Applications/`。
3. 由于社区测试版尚未经过 Apple 付费公证，首次运行前在终端清除 Gatekeeper 隔离属性：

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

---

## 5. 把闲置的 16 GB 老 Mac 变成静音家庭 Wi-Fi AI 服务器

```bash
tarkh --lan --no-open
```

通过家庭局域网 Wi-Fi（自动启用 Bearer 令牌认证）为手机、笔记本及编程代理（OpenCode、Claude Code、Cline、Roo）提供离线推理服务。

---

## 6. 在 macOS 上从源码编译

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac (2013-2020 AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# 2013 年前老款 Intel Mac (SSE4.2, 无 AVX2, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. 欢迎提交测试反馈

运行 `quanta_core --doctor` 并在 GitHub Issues 中附上你的 Mac 型号、macOS 版本、所用二进制文件以及实测 `pp` / `tg` (`tok/s`)。

作者：Ruben Torney ([rubentorney.com](https://rubentorney.com))
