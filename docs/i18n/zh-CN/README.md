<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="Tarkh 单色极简应用图标" />
</p>

<h1 align="center">Tarkh — 端侧隐私 AI 推理引擎、移动应用、桌面客户端与树莓派 5 完整方案</h1>

<p align="center"><a href="../../../README.md">English</a> · <b>简体中文</b> · <a href="../zh-TW/README.md">繁體中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../de/README.md">Deutsch</a> · <a href="../it/README.md">Italiano</a> · <a href="../vi/README.md">Tiếng Việt</a> · <a href="../id/README.md">Bahasa Indonesia</a> · <a href="../th/README.md">ไทย</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../ar/README.md">العربية</a></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="下载 Tarkh v1.3.0 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B 移动端模型"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B 移动端模型"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini 移动端模型"/></a>
</p>

**Tarkh `v1.3.0`** 是一套完全自包含的本地隐私 AI 生态体系，核心由零依赖 C++20 ARM64 推理引擎（`quanta_core/`，仅 `2.2 MiB`）、瑞士极简风 Android 应用（`quanta_app/`，`19.94 MB` 精简 ARM64 APK）、免安装内置 **USB-C Web UI**、**纯 Rust 编写的 `tarkh-desktop`（`637–684 KB` 静态二进制文件）**以及**原生树莓派 5（16 GB）**加速支持共同构成——具备**四大原生 C++20 架构**、全面领先官方 Unsloth Dynamic 2.0 的精选**移动端模型库**、**Vulkan KGSL 不可换出 UMA 内存锁定（`0.0 MiB` swap）**、**USB-C / 蓝牙接力（Continuity）**，**全程零云端请求、零 API 密钥**：

1. **`Nanbeige4.3-3B`（全新原生 44 层循环引擎 + Tarkh Boost）** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF)：零剪枝 `2.46 GiB` `Mobile-GSQ-Q4_0` + `469 MiB` 预打包 DFlash2 block-8 草稿模型（`0.01 s` 冷启动，`0-ULP` 无损精度），达到 **`80.42%` 综合平均分**（**`100%` 工具调用**、**`84.2%` MBPP+**、**`87.3%` GSM8K**），Galaxy S24 Ultra 实测 **`19.9 tok/s`**，树莓派 5 实测 **`6.61 tok/s`**。
2. **`Qwen4-35B-A3B`（0% 剪枝 `256E-Unpruned-v2` + 原生视觉 + 树莓派 5 `v6.3` Turbo）** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)：在原厂 **12 GB Galaxy S24 Ultra** 上达到 **`8.9 / 10`** 实测生成质量（`6.06 GiB` Vulkan KGSL 锁存 + `246 MiB` Dec-7 `SymQ2` MTP → Python **`10.91 tok/s`** / 代码编辑 **`15.08 tok/s`** `2.21×`），在**树莓派 5（16 GB）**原生运行达 **`15.20 tok/s` CLI / `14.41 tok/s` 实时 SSE**（较 `v4` 提升 `+95%`，`0` swap），并支持原生 `quanta_core --mmproj` **Qwen4 视觉**开关（`Fixes #6`）。
3. **`MiniCPM5-15B-A2.5B`（0% 剪枝 `160E-Hybrid8L-1KChat-v13PV`）** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)：`5.74 GiB` 权重 100% 锁定于 Vulkan KGSL 内存中（KLD 降低 `-31.0%`，**`8.8 / 10`**），通过 MSA-2 + `K8V4` 实现短文本 **`24.13 tok/s`** · **`16K` 上下文 `15.69 tok/s`**（`3.23×`） · **`32K` 上下文 `12.84 tok/s`**。
4. **`Inkling-2-Mini`（`128K` 常驻内存 `Q4_0` KV）** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)：紧凑型 `3.17–3.27 GiB` 循环 MoE 模型（`B=1` 达 `28.5 tok/s`，**`128K` 上下文仍达 `19.3 tok/s`** 且磁盘溢出 `0 MiB`）+ 可选单步 LoRA 自投机包（`89.5%–92.6%` 精确接受率）。
5. **Tarkh 移动端智能体模型库（10+ 专为端侧训练的 5B 以下模型）** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF)：涵盖 Qwen3、Qwen3.5、Ministral-3、Granite-4.0、Phi-4-mini、Llama-3.2、Gemma-3、SmolLM3、LFM2.5 及 `Tarkh-Slides-0.8B`（离线生成 PPTX）的蒸馏与 QAT 量化移动端 GGUF 模型（`0.40–5.03 GB`），在同等或更小体积下，比官方 Unsloth Dynamic 2.0 高出 **`+11.6` 至 `+35.6` TPAI 分**。

<p align="center">
  <img src="../../../reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Tarkh v1.3.0 发布亮点" />
</p>

---

## `v1.3.0` 新特性一览

- **原生 `Nanbeige4.3-3B` 44 层循环引擎（`quanta_core/nanbeige.hpp`）+ Tarkh Boost**：完整实现 22×2 循环 Transformer（`44` 个逻辑层），集成 `148× TileQ4_0_4r` NEON SDOT / `i8mm` 计算内核与预打包 `DF2P` DFlash2 block-8 投机解码（`0.01 s` 启动，`0-ULP` 无损）——Galaxy S24 Ultra 实测 **`19.9 tok/s`**（较 `B=1` 提速 `3.67×`），树莓派 5 实测 **`6.61 tok/s`**（提速 `3.46×`）。
- **原生树莓派 5（16 GB）支持与 `v6.3` Turbo 引擎**：在原厂树莓派 5 ARM Cortex-A76（`2.4 GHz`）上，通过块交错 DOTPROD 内核、Flat-6 MoE 路由、三阶段惰性 `lm_head` 以及完整的服务端 MTP prompt KV 同步，`Qwen4-35B-A3B 256E-Unpruned`（`0%` 剪枝）实现 CLI 峰值 **`15.20 tok/s`** 与实时 HTTP SSE **`14.41 tok/s`**（`0.32 s` TTFT，`77.5%–87.5%` MTP 接受率，`0` swap）。内置一键安装脚本 [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) 以及预编译静态 musl `aarch64`（`684 KB`）与 `armv7`（`659 KB`）二进制文件。
- **纯 Rust 编写的 `tarkh-desktop v1.3.0`（`637 KB` Linux 静态二进制文件，零第三方 crate 依赖）**：三栏式瑞士单色极简桌面工作区与 OpenAI 网关，具备**实时 `⚡ KV Cache %` 遥测**、默认关闭 Think 模式、`@file` 上下文固定、干净的临时文件夹工作区隔离，以及一键连接手机（USB-C / 蓝牙）、树莓派 5 或本地 `quanta_core`。
- **全面升级的内置 USB-C Web UI 与模型库**：用 USB-C 线将手机连到任意电脑，直接打开 `http://127.0.0.1:8080/` 即可使用——无需安装任何客户端，支持圆角浮动瑞士单色极简横幅、完整深/浅色模式切换，以及内置 **11 款模型的模型库**，可直接从电脑浏览器查看并切换模型。
- **极简双模式 Tarkh 接力 Continuity（`[ Host | Client ]`）**：通过 **经典蓝牙 SPP / BLE** 连接两台 Android 设备（如 Galaxy S24 Ultra → Galaxy Tab）——功耗极低、零 Wi-Fi 热点耗电，甚至在飞行模式下也能正常运行。
- **`Qwen4-35B` 原生视觉支持（`quanta_core/qwen4_vision.hpp`，`Fixes #6`）**：`quanta_core` 直接内置 27 层 ViT `mmproj-Qwen4-35B-A3B-Q8_0.gguf` 视觉编码支持（树莓派 5 图像编码耗时 `2.93 s`），输入栏提供一键视觉“眼睛”开关。
- **Vulkan KGSL 不可换出 UMA 内存锁定（`--vk-lock`）**：在未 Root 的 Android 设备上，将 `4.5–6.06 GiB` 模型权重锁定至 GPU 驱动的 `HOST_CACHED` UMA 内存中（`VmSwap = 0.0 MiB`，吞吐量提升 `+31.5%` 至 `+53.4%`，TTFT 提速 `2.8×–4.5×`）。
- **多轮上下文与联网搜索记忆留存**：在后续多轮追问中完整保留联网搜索事实、KV 前缀检查点与已中断生成的上下文，避免重复无效检索。
- **Apple Silicon（macOS / iOS — *实验性构建 · 现已可测*）**：进程内 C-ABI（`QuantaCore.xcframework`）已在 `macos-15` CI 上完成四大引擎（`Qwen4`、`MiniCPM5`、`Inkling-2`、`Nanbeige4.3`）的编译与验证。详见 [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)。

---

## 全新界面与 `1.0×` 原速实机录屏

### 1. 原生树莓派 5（16 GB）— `Qwen4-35B-A3B`（`256E-Unpruned`，`0%` 剪枝）达 `15.20 tok/s` CLI / `14.41 tok/s` 实时 SSE

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="树莓派 5 16GB 运行 0% 剪枝 Qwen4-35B-A3B 实时流式输出达 14.41 tok/s（1.0x 原速，quanta_core v6.3）" />
  </a><br/>
  <sub><b>树莓派 5（16 GB）· 1.0× 原速实时 SSE</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> 服务端实时输出 <code>14.41 tok/s</code>（<code>0.32 s</code> TTFT，<code>77.5%</code> MTP 接受率，<code>15.20 tok/s</code> CLI 峰值，<code>0</code> swap，<code>2400 MHz</code>） · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">观看 1.0× 遥测实录 MP4</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">观看 v1.3.0 完整发布宣传片</a></sub>
</p>

<p align="center">
  <img src="../../../reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="0% 剪枝 Qwen4-35B-A3B 在树莓派 5 上从 quanta_core v4 到 v6.3 的提速对比" />
</p>

### 2. 免安装 USB-C Web UI 与内置模型库（直接由手机端提供服务）

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.0 USB-C Web UI 浅色模式及圆角浮动横幅" /></a><br/>
      <sub><b>USB-C Web UI（浅色模式）</b> — 通过 USB-C 即插即用的免安装浏览器工作区 · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">观看 1.0× 实录 MP4</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.0 USB-C Web UI 内置模型库" /><br/>
      <sub><b>内置 Web 模型库</b> — 直接在电脑浏览器中浏览并切换 Tarkh 移动端模型（<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">深色模式截图</a>）</sub>
    </td>
  </tr>
</table>

### 3. 纯 Rust 桌面客户端 `tarkh-desktop v1.3.0`（`637 KB` 静态二进制，`⚡ KV Cache %` 遥测）

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.0 浅色模式与 KV Cache 遥测" /></a><br/>
      <sub><b>Tarkh Desktop（浅色模式）</b> — 三栏工作区 + 实时 <code>⚡ KV Cache %</code> · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">观看 1.0× 实录 MP4</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 曜石黑深色模式" /><br/>
      <sub><b>Tarkh Desktop（曜石黑深色模式）</b> — 纯 Rust std 实现，x86_64 仅 <code>637 KB</code> / 树莓派 5 aarch64 仅 <code>684 KB</code>（<a href="../../../tarkh_desktop/README.md">桌面端文档</a>）</sub>
    </td>
  </tr>
</table>

### 4. 全新 Tarkh Android 应用界面（`19.94 MB` 精简 ARM64 APK）

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.0 Android 模型中心与内存感知模型库" /><br/>
      <sub><b>内存感知模型中心</b> — 针对 6–24 GB 机型自动适配，附带实时能力徽章</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.0 通过 USB-C 与蓝牙共享算力" /><br/>
      <sub><b>共享算力（USB-C 与蓝牙）</b> — 一键配置 OpenCode、Cline、Claude Code 与 Web UI</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.0 曜石黑对话工作区界面" /><br/>
      <sub><b>曜石黑对话工作区</b> — 离线对话、视觉开关、PDF/PPTX 导出与 Continuity 接力</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — 质量与速度基准测试

直接内置于 `quanta_core/nanbeige.hpp`（`22×2 = 44` 个循环层，`TileQ4_0_4r` + `DF2P` DFlash2 block-8 草稿模型，`0%` 剪枝，`2.46 GiB`）：

<p align="center">
  <img src="../../../reports/tarkh_v13_nanbeige43_boost_bench.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost 与官方基础版 5 项基准测试对比" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../../reports/tarkh_v13_nanbeige43_s24_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost 在 Samsung Galaxy S24 Ultra 上的速度表现（19.9 tok/s）" />
    </td>
    <td width="50%">
      <img src="../../../reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost 在树莓派 5 上的速度表现（6.61 tok/s）" />
    </td>
  </tr>
</table>

---

## Tarkh 移动端智能体模型库 vs. 官方 Unsloth Dynamic 2.0

[`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) 中的每一款轻量智能体模型，均采用 Tarkh 量化感知蒸馏与模型融合（model-soup）流程训练，并与官方 Unsloth Dynamic 2.0 GGUF 进行同台对比测试（亦可观看 [`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4)）：

<p align="center">
  <img src="../../../reports/tarkh_vs_unsloth_pareto_frontier.svg" width="100%" alt="Tarkh 移动端智能体模型库与官方 Unsloth Dynamic 2.0 帕累托前沿对比" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../../reports/tarkh_vs_unsloth_head2head_bars.svg" width="100%" alt="与 Unsloth Dynamic 2.0 直接对比柱状图得分" />
    </td>
    <td width="50%">
      <img src="../../../reports/tarkh_cross_architecture_proof.svg" width="100%" alt="跨越 10 个模型家族的跨架构验证" />
    </td>
  </tr>
</table>

<p align="center">
  <img src="../../../reports/tarkh_slides_2b_benchmark.svg" width="78%" alt="Tarkh-Slides 离线企业级 PPTX 模型基准测试" />
</p>

---

## 模型阵容（与 Hugging Face 100% 同步）

### 1. `Nanbeige4.3-3B`（44 层循环架构）— [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *（`v1.3.0` 新增）*

| HF 线上文件 | 体积 | 剪枝率 | 5 项测试质量（`Macro` / `Tool-Call` / `MBPP+`） | Galaxy S24 Ultra（`--vk-lock`） | 树莓派 5（16 GB） |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% `0-ULP` 无损** | `0.01 s` 启动 · `acc 66–77%` | `0.01 s` 启动 · `520 ms` 校验 |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B 混合 MoE + Gated DeltaNet + Flash 流式 PLE（1.6 亿行 n-gram 表占用 `0 MiB` 内存）+ 原生 Dec-7 MTP / DFlash2 / 原生视觉（`quanta_core/qwen4_vision.hpp`）：

| 模型 / 配套文件（HF 线上） | 磁盘占用 / 活跃内存 | 剪枝率 | 质量（`Live` / `Blind PPL`） | S24 Ultra（`quanta_core v1.3.0`） | 树莓派 5（`v6.3` Turbo） |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%`** (`256E`) | **`8.9 / 10`** *(0% 剪枝)* | **`10.91`** Python · **`15.08`** 代码编辑 (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** 实时 SSE (`0` swap) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | 适配 8–16 GB ARM64 |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`, `3.53 GiB` 内存) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | 16 GB 手机 / GPU / Apple Silicon | RTX 3090 达 `132.6–168.0 tok/s` |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% 比特精确** | **`10.91`** Python · **`15.08`** 代码编辑 (`-218 MiB`) | 移动端推荐 MTP 草稿模型 |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% 比特精确** | `1.92×` CPU | 树莓派 5 达 **`15.20 tok/s`** (`87.5%` 接受率 · `23.6 ms` 草稿) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | 原生视觉 / DF2 | 一键视觉开关 (`Fixes #6`) · `2.02×` DF2 | 树莓派 5 256×256 ViT 编码 **`2.93 s`** |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| 模型 / 配套文件（HF 线上） | 体积 / 活跃内存 | 剪枝率 / `K` | 盲测 KLD | S24 Ultra 短文本 / `16K` / `32K`（`0` swap） | 实测质量 | 目标设备 |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **12 GB 旗舰手机 — 编程与 `32K` 长文本主力** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **12 GB 手机 — 极致裸速度** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | 前瞻预取 | 2 层专家预取器 | 无损 | 可选流式预取器 |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| 模型 / 配套文件（HF 线上） | 体积 | 剪枝率 / `K` | 盲测 KLD / Top-1 | S24 Ultra `4K`（`B=1` / `pp256`） | S24 Ultra `128K`（`0` 磁盘溢出） | 目标设备 |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(剩余 `5.18 GiB`)* | **6–12 GB 手机（`128K` 极速）** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(剩余 `4.97 GiB`)* | **8–12 GB 手机（紧凑高质量）** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | RTX 3090 达 `61.7 tok/s` | *仅限 16 GB+* | **16 GB+ 手机、树莓派 5、桌面 GPU** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% 无损** (`@tarat_211`) | CPU 接受率 **`89.5%–92.6%`** · S24U **`83.5%`** | 比特精确 SWA KV 回滚 | 可选 `--self-spec-lora` |

---

### 5. 精选 5B 以下移动端智能体模型库 — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *（`v1.3.0` 新增）*

| 模型（Tarkh 模型中心与 USB-C Web 模型库内一键下载） | 体积 | 对比 Unsloth Dynamic 2.0 核心成绩 | 内存档位 |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`**（较 Unsloth 0.6B 高 `+35.6` — 反超 Unsloth 2B！）· S24U `62 tok/s` | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20（`98.5` FR）· S24U `47.9 tok/s` | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · S24U `37 tok/s` | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · S24U `22 tok/s` | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · 紧凑型混合智能体 | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`**（较 Unsloth 高 `+11.6` 至 `+26.2`） | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`**（较 Unsloth 高 `+13.4`） | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · HumanEval `90%`（`Phi-4-mini`） | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## Continuity 接力与算力协同架构（USB-C · 蓝牙 · 树莓派 5 · Tarkh Desktop）

<p align="center">
  <img src="../../../reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.0 Continuity 协同架构 — USB-C Web UI、蓝牙平板配对、Tarkh Desktop 与树莓派 5" />
</p>

<p align="center">
  <img src="../../../reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Tarkh v1.3.0 MSA-2 与 QSA 在 Samsung Galaxy S24 Ultra 上的长上下文扩展表现" />
</p>

- **应用完整用户指南**：[docs/APP-GUIDE.md](./APP-GUIDE.md)
- **移动算力服务端指南（USB-C Web UI、蓝牙 RFCOMM、OpenCode / Claude Code / Cline）**：[docs/USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md)
- **树莓派 5 / Linux ARM64 指南（原生 `15.20 tok/s` Qwen4 + `6.61 tok/s` Nanbeige + 网关）**：[docs/RASPBERRY-PI.md](./RASPBERRY-PI.md)
- **纯 Rust 桌面重客户端（`tarkh-desktop`）**：[tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon（iOS / iPadOS / macOS — *实验性构建 · 现已可测*）**：[docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## 60 秒快速安装与运行

1. **Android 应用（`19.94 MB` 精简 ARM64 APK）**：前往 [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) 下载 `Tarkh-v1.3.0-arm64.apk`（支持双 ISA `i8mm` + 通用 ARM64 自动调度）。
2. **添加模型（内置模型库或零拷贝拖放目录）**：进入 **Tarkh → Models**，从内存感知模型库中下载（`Nanbeige4.3-3B Tarkh Boost`、`Tarkh-Agent-Mobile-GGUF`、`Qwen4-35B`、`MiniCPM5-15B`、`Inkling-2-Mini`），或将 `.gguf` 文件直接拷贝至 `/Android/media/dev.quanta.quanta_app/models/` 并点击 **Rescan（重新扫描）**。
3. **连接电脑、平板或树莓派 5**：
   - **USB-C Web UI（免安装）**：用 USB-C 数据线连接手机，运行 `adb forward tcp:8080 tcp:8080`，然后在任意桌面浏览器打开 `http://127.0.0.1:8080/`。
   - **Tarkh Desktop（`637 KB` Linux 静态二进制）**：`./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **蓝牙接力（手机 ↔ 平板 / 电脑）**：打开 **Tarkh Continuity (`Host | Client`)**，或在电脑端运行 `python3 bin/tarkh-bridge.py --bt auto --port 8080`。
   - **树莓派 5（16 GB）**：运行 `./bin/install-raspberry-pi.sh`，或原生启动 `quanta_core`（Qwen4-35B 达 `15.20 tok/s` CLI / `14.41 tok/s` 实时 SSE，Nanbeige4.3-3B 达 `6.61 tok/s`）。

---

## 从源码构建与验证门禁

```bash
# 1. 构建双 ISA ARM64 Android 推理引擎（libquanta_core.so + libquanta_core_i8mm.so，NDK 28）
./bin/build-quanta-core.sh

# 2. 运行宿主机 C++20 单元测试（35/35 算子内核 + Nanbeige 44 层循环 + BPE + Qwen4 视觉 + Inkling 自投机）
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. 验证 Apple Silicon C-ABI 语法、蓝牙 TKBT 桥接及纯 Rust Tarkh Desktop 自检
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.0 && ./dist/desktop-v1.3.0/tarkh-desktop-linux-x86_64 --self-test

# 4. 运行 Flutter 静态分析（0 问题）、测试套件（75/75 PASS）及 <20 MB 精简 ARM64 APK 构建
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
